"""Temporal outpainting on the native H3 frame and latent grids."""
import logging
from types import MethodType, SimpleNamespace

import torch

from .budget import budget_info
from .conditioning import picture_size, probe_video, prompt_text, video_cost
from .core import temporal_shape, video_latent_t
from .frame_grid import align_frame_count, MIN_TRAINED_FRAMES


def window_starts(total, length, overlap):
    if total == length:
        return (0,)
    from comfy.context_windows import create_windows_static_standard
    handler = SimpleNamespace(context_length=video_latent_t(length),
                              context_overlap=video_latent_t(overlap))
    windows = create_windows_static_standard(video_latent_t(total), handler, {})
    if any(w[0] % 5 or len(w) != handler.context_length for w in windows):
        raise ValueError("Unsupported H3 context window alignment")
    return tuple(w[0] // 5 * 17 for w in windows)


def audio_length(total, length, start):
    # MiniMaxH3.map_context_window_to_modalities rounds both absolute edges.
    audio = temporal_shape(total)[2]
    return round((start + length) * audio / total) - round(start * audio / total)


def plan_windows(frame_count, width, height, clip, images, p):
    total = align_frame_count(frame_count)
    if not p.get("sliding_window"):
        return total, (0,)
    ceiling, _ = budget_info()
    text = prompt_text(p["prompt"], images)
    pictures = sum(w * h // 1024 for w, h in
                   (picture_size(image, width, height) for image in images))
    limit = min(total, p["window_frames"])
    length = limit - (limit - 5) % 17
    # The tokenizer emits one placeholder per still and frame pair. Only
    # the dimensions and timestamps matter for planning, never the pixels.
    dummy = torch.zeros((1,32,32,3), device="cpu")
    while length >= min(total, 22):
        overlap = min(align_frame_count(p["window_overlap"]), length - 17)
        starts = window_starts(total, length, overlap)
        tokens = video_latent_t(length)
        audio = max(audio_length(total, length, start) for start in starts)
        base = tokens * (width // 32) * (height // 32) + 2 * audio + 2 * pictures
        minimum = video_cost(32, 32, tokens, (length + 23) // 24)
        if base + minimum <= ceiling:
            items = [{"type":"image", "data":dummy} for _ in images]
            _, _, pairs, raw = probe_video(clip, text, items, dummy.expand(length,-1,-1,-1), length)
            if base + raw + video_cost(32,32,tokens,pairs) <= ceiling:
                break
        length -= 17
    else:
        raise ValueError("H3 cannot fit even the shortest window. Reduce padding or reference image size.")
    if len(starts) > 1:
        logging.info("H3 sliding window: %d windows of %d frames, minimum overlap %d, total %d",
                     len(starts), length, overlap, total)
        if length < MIN_TRAINED_FRAMES:
            logging.warning("H3 window below %d frames. Temporal consistency may suffer.", MIN_TRAINED_FRAMES)
    return length, starts


class SourceTimeline:
    """Assemble the unmodified VAE input before the single native sampling run."""
    def __init__(self, frame_count):
        self.total = align_frame_count(frame_count)
        self.end = 0
        self.video = self.mask = None

    def append(self, start, latent):
        offset = start // 17 * 5
        video, _ = latent["samples"].unbind()
        mask, _ = latent["noise_mask"].unbind()
        if self.video is None:
            self.video, self.mask = (torch.empty((*x.shape[:2], video_latent_t(self.total), *x.shape[3:]),
                                                dtype=x.dtype, device="cpu") for x in (video, mask))
        end = offset + video.shape[2]
        if offset > self.end or end <= self.end or end > self.video.shape[2]:
            raise ValueError("Discontinuous H3 source timeline")
        # Choose the encode with more temporal context at each shared position.
        # No completed samples are stitched or blended here.
        cut = (offset + self.end) // 2
        self.video[:, :, cut:end].copy_(video[:, :, cut-offset:])
        self.mask[:, :, cut:end].copy_(mask[:, :, cut-offset:])
        self.end = end

    def finish(self):
        from comfy.nested_tensor import NestedTensor
        if self.end != self.video.shape[2]:
            raise ValueError("Incomplete H3 source timeline")
        audio = self.video.new_zeros((1,32,2,temporal_shape(self.total)[2]))
        return {"samples": NestedTensor((self.video, audio)),
                "noise_mask": NestedTensor((self.mask, torch.ones_like(audio)))}


def _select_condition(self, cond_in, x_in, window, device=None):
    # The stock region heuristic uses the center ratio, which can repeat a
    # region at the last shifted window. Route by exact H3 latent start.
    if cond_in:
        if len(cond_in) != len(self.reds_offsets):
            raise RuntimeError("H3 conditioning count differs from the native window count")
        index = self.reds_offsets[window.index_list[0]]
        cond_in = [cond_in[index]]
    selected = type(self).get_resized_cond(self, cond_in, x_in, window, device)
    if not selected:
        return selected
    # H3 initially builds a layout for the full timeline. Replace it with
    # the actual per-forward layout and check its packed size before attention.
    from comfy.ldm.minimax.model import PackedLayout
    values = selected[0]["model_conds"]
    payload = values["minimax_payload"]
    refs = payload.cond["refs"]
    count = len(window.index_list)
    if refs[-1]["latent_t"] != count:
        raise ValueError("H3 reference and context lengths differ")
    if index not in self.reds_layouts:
        text = values["c_crossattn"].cond.shape[1]
        audio = len(window.get_window_for_modality(1).index_list)
        layout = PackedLayout(text, count, x_in.shape[-2], x_in.shape[-1], audio, refs=refs)
        ceiling, _ = budget_info()
        if layout.seq_len > ceiling:
            raise ValueError(f"H3 context {index+1} packs {layout.seq_len} tokens, exceeding {ceiling}")
        logging.info("H3 native context %d: %d/%d packed tokens", index+1, layout.seq_len, ceiling)
        self.reds_layouts[index] = layout
    values["minimax_payload"] = payload._copy_with(dict(payload.cond, layout=self.reds_layouts[index]))
    return selected


def native_context(model, length, starts, p, steps):
    import inspect
    from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode as Native
    if "sequential_steps" not in inspect.signature(Native.execute).parameters:
        raise RuntimeError("Update ComfyUI for MiniMax H3 sequential context windows.")
    overlap = min(align_frame_count(p["window_overlap"]), length - 17)
    warm = min(p["sequential_steps"], steps)
    carry = min(align_frame_count(p["carry_frames"]), length)
    model = Native.execute(model, length, overlap, p["fuse_method"], freenoise=False,
                           split_conds_to_windows=False, sequential_steps=warm, carry_frames=carry)[0]
    handler = model.model_options["context_handler"]
    handler.reds_layouts = {}
    handler.reds_offsets = {start // 17 * 5: i for i, start in enumerate(starts)}
    handler.get_resized_cond = MethodType(_select_condition, handler)
    logging.info("H3 native contexts: %d sequential steps per window, %d joint steps, carry %d, fuse %s",
                 warm, steps-warm, carry if warm else 0, p["fuse_method"])
    return model, (len(starts), warm)
