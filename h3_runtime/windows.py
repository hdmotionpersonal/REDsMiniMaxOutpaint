"""Temporal outpainting on the native H3 frame and latent grids."""
import logging

import torch

from .budget import budget_info
from .conditioning import picture_size, probe_video, prompt_text, video_cost
from .core import temporal_shape, video_latent_t
from .frame_grid import align_frame_count, MIN_TRAINED_FRAMES


def window_starts(total, length, overlap):
    """Distribute whole cycles evenly so the final window has full context."""
    if total == length:
        return (0,)
    cycles = (total - length) // 17
    stride = (length - overlap) // 17
    if stride < 1 or cycles < 1 or (total - length) % 17:
        raise ValueError("Invalid H3 window grid")
    intervals = (cycles + stride - 1) // stride
    return tuple(17 * (i * cycles // intervals) for i in range(intervals + 1))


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
    while length >= min(total, 39):
        _, tokens, audio = temporal_shape(length)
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
    overlap = min(align_frame_count(p["window_overlap"]), length - 17)
    starts = window_starts(total, length, overlap)
    if len(starts) > 1:
        logging.info("H3 sliding window: %d windows of %d frames, minimum overlap %d, total %d",
                     len(starts), length, overlap, total)
        if length < MIN_TRAINED_FRAMES:
            logging.warning("H3 window below %d frames. Temporal consistency may suffer.", MIN_TRAINED_FRAMES)
    return length, starts


class Timeline:
    """Keep only the stitched video on CPU. Audio diffusion stays local."""
    def __init__(self, frame_count):
        self.total = video_latent_t(align_frame_count(frame_count))
        self.end = 0
        self.video = self.mask = None

    def anchor(self, start, latent):
        offset = start // 17 * 5
        overlap = self.end - offset
        if not overlap:
            return
        video, _ = latent["samples"].unbind()
        mask, _ = latent["noise_mask"].unbind()
        if overlap < 2 or overlap >= video.shape[2]:
            raise ValueError("Invalid H3 latent overlap")
        # Carry generated border cells into the next inpainting context.
        # Leave the trailing part free to respond to the new source frames.
        anchor = overlap // 2
        prefix = video[:, :, :anchor]
        active = mask[:, :, :anchor]
        prior = self.video[:, :, offset:offset+anchor].to(prefix)
        prefix.copy_(torch.where(active.bool(), prior, prefix))
        active.zero_()

    def append(self, start, sampled):
        offset = start // 17 * 5
        video, _ = sampled["samples"].unbind()
        mask, _ = sampled["noise_mask"].unbind()
        video, mask = video.detach().cpu(), mask.detach().cpu()
        if self.video is None:
            self.video, self.mask = (x.new_empty((*x.shape[:2], self.total, *x.shape[3:]))
                                     for x in (video, mask))
        overlap = self.end - offset
        end = offset + video.shape[2]
        if offset > self.end or end <= self.end or end > self.total:
            raise ValueError("Discontinuous H3 output timeline")
        if overlap:
            # Keep the anchored prefix exactly. Blend the remaining shared
            # timesteps, including VAE context differences at window edges.
            first = overlap // 2
            phase = torch.arange(1, overlap-first+1, device="cpu", dtype=torch.float32) / (overlap-first+1)
            weight = (0.5 - 0.5 * torch.cos(torch.pi * phase)).to(video).view(1,1,-1,1,1)
            self.video[:, :, offset+first:self.end].lerp_(video[:, :, first:overlap], weight)
        self.video[:, :, self.end:end].copy_(video[:, :, overlap:])
        self.mask[:, :, self.end:end].copy_(mask[:, :, overlap:])
        self.end = end

    def finish(self):
        if self.end != self.total:
            raise ValueError("Incomplete H3 output timeline")
        return {"samples": self.video, "noise_mask": self.mask}
