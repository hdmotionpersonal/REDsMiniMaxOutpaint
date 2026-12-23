"""Red'sMiniMaxOutpaint — ComfyUI node."""
import asyncio
from fractions import Fraction
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
AGENT_ONLY = (_ROOT / ".agent-only").is_file() or not (_ROOT / "web" / "editor.js").is_file()
if not AGENT_ONLY:
    import cv2
from aiohttp import web

import torch
from comfy_api.latest import InputImpl, Types
import folder_paths
import nodes
import comfy.samplers
import comfy.utils
import comfy.model_management

from .h3_runtime.reframe import prepare_reframe_plate
from .h3_runtime.conditioning import condition
from .h3_runtime.budget import DEFAULT_BUDGET, budget_info
if not AGENT_ONLY:
    from .tips import TIPS
from .model_downloads import CATALOG, installed, model_status, start_download
from .h3_runtime.windows import SourceTimeline, audio_length, native_context, plan_windows
from .h3_runtime.window_source import WindowReader, open_source
from .h3_runtime.h3_lora_compat_advanced import load_minimax_h3_lora_model


NAME = "Red'sMiniMaxOutpaint"


def choice(key, optional=False):
    group = CATALOG[key][0]
    files = folder_paths.get_filename_list(group)
    found = installed(key, files)
    if key == "model" and not files:
        files = ["None"]
    if optional:
        files = ["None", *files]
    return (files, {"default": found or (files[0] if files else "")})


def integer(value, maximum=8192, minimum=0):
    return ("INT", {"default": value, "min": minimum, "max": maximum})


def strength():
    return ("FLOAT", {"default": 1., "min": -5., "max": 5., "step": .05})


def video_path(filename):
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / filename).resolve()
    if (not path.is_relative_to(root) or not path.is_file() or
            path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}):
        raise ValueError("Select a valid clip with Load Video.")
    return path


def frames(filename):
    video = InputImpl.VideoFromFile(str(video_path(filename)))
    fps = float(video.get_frame_rate())
    if fps != 24:
        raise ValueError(f"H3 ReFrame requires 24 fps, received {fps}.")
    source = video.get_components()
    audio = source.audio
    if audio is None:
        audio = {"waveform": torch.zeros(1, 2, round(len(source.images)*48000/fps), device="cpu"),
                 "sample_rate": 48000}
    return source.images[..., :3], audio, fps


def decode_sources(graph):
    """Collect producers connected to VIDEO or IMAGE in the submitted graph."""
    return {str(link[0]) for node in graph.values() if isinstance(node, dict)
            for link in (node.get("inputs") or {}).values()
            if isinstance(link, (list, tuple)) and len(link) == 2 and link[1] in (0, 3)
            and isinstance(link[0], (str, int))}


def mark_decode_requests(request):
    # Downstream connections normally do not affect the producer's cache key.
    graph = request.get("prompt", {})
    if isinstance(graph, dict):
        sources = decode_sources(graph)
        for uid, node in graph.items():
            if isinstance(node, dict) and node.get("class_type") in (NAME, AGENT) and isinstance(node.get("inputs"), dict):
                node["inputs"]["decode_requested"] = str(uid) in sources
    return request


def media_outputs(video, audio, fps, frame_count, vae, decode):
    if not decode:
        return None, audio, float(fps), None, video
    logging.info("H3 decoding final video for VIDEO / IMAGE outputs")
    images = nodes.VAEDecodeTiled().decode(vae, video, 512, 64, 64, 8)[0]
    if len(images) < frame_count:
        raise ValueError(f"H3 decoded {len(images)} frames for a {frame_count}-frame source")
    images = images[:frame_count]
    movie = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(fps)))
    return movie, audio, float(fps), images, video


def outputs(sampled, audio, fps, frame_count=None, vae=None, decode=False):
    from comfy_extras.nodes_lt import LTXVSeparateAVLatent
    video = LTXVSeparateAVLatent.execute(sampled)[0]
    return media_outputs(video, audio, fps, frame_count, vae, decode)


def thumbnail(filename, index):
    cap = cv2.VideoCapture(str(video_path(filename)), cv2.CAP_FFMPEG)
    try:
        n = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not 0 <= index < n:
            raise ValueError("Invalid frame index")
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError("Cannot seek to requested frame")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Could not decode video")
        h, w = frame.shape[:2]
        scale = min(1, 960 / w, 540 / h)
        if scale < 1:
            frame = cv2.resize(frame, (max(1,round(w*scale)), max(1,round(h*scale))),
                               interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Cannot encode preview")
        return jpeg.tobytes(), {"X-Width": str(w), "X-Height": str(h), "X-Frames": str(n),
                                "X-Fps": str(cap.get(cv2.CAP_PROP_FPS)), "Cache-Control": "no-store"}
    finally:
        cap.release()


async def preview(request):
    try:
        data, headers = await asyncio.to_thread(thumbnail, request.query.get("file", ""),
                                                int(request.query.get("frame", "0")))
        return web.Response(body=data, headers=headers, content_type="image/jpeg")
    except (ValueError, OSError, cv2.error, OverflowError):
        raise web.HTTPBadRequest(text="Cannot read video frame")


async def refresh_preview(request):
    from .preview_override import rebuild_step
    try:
        params = await request.json()
        fps = int(params["fps"])
        if not 1 <= fps <= 60:
            raise ValueError
        result = await asyncio.to_thread(rebuild_step, str(params["run"]), int(params["step"]), fps)
    except (KeyError, ValueError, TypeError):
        raise web.HTTPBadRequest()
    if result is None:
        raise web.HTTPNotFound(text="Preview cache expired")
    return web.Response(body=result, content_type="image/webp", headers={"Cache-Control": "no-store"})


server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
if server is not None:
    server.add_on_prompt_handler(mark_decode_requests)
if server is not None and not AGENT_ONLY:
    server.routes.get("/reds_outpaint/models")(model_status)
    server.routes.post("/reds_outpaint/models/{key}")(start_download)
    server.routes.get("/reds_outpaint/frame")(preview)
    server.routes.post("/reds_outpaint/retime")(refresh_preview)


def canvas(rgb, left, right, top, bottom, feather):
    n, h, w, _ = rgb.shape
    H, W = h + top + bottom, w + left + right
    if min(H,W) < 32 or H % 32 or W % 32 or max(left,right,top,bottom) <= 0:
        raise ValueError(f"Add space and align canvas {W} × {H} to 32 px with Snap.")
    # Signed margins describe the intersection in source coordinates.
    x0, x1 = max(0,-left), w + min(0,right)
    y0, y1 = max(0,-top), h + min(0,bottom)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Keep part of the source inside the canvas.")
    src = rgb[:, y0:y1, x0:x1].detach().to(device="cpu", dtype=torch.float32)
    h, w = src.shape[1:3]
    left, right, top, bottom = (max(0,m) for m in (left,right,top,bottom))
    padded = torch.full((n, H, W, 3), 128 / 255, dtype=torch.float32)
    padded[:, top:top+h, left:left+w] = src
    y, x = torch.arange(H)[:, None] - top, torch.arange(W) - left
    distance = torch.full((H, W), max(H, W, feather + 1))
    for margin, edge in ((left, x), (right, w-1-x), (top, y), (bottom, h-1-y)):
        if margin:
            distance = torch.minimum(distance, edge)
    hole = (distance < 0).float()
    alpha = (1 - (distance + 1).float() / (feather + 1)).clamp_(0, 1)
    return padded, *(m.expand(n, H, W) for m in (hole, alpha, (alpha == 0).float()))


def call(name, *args):
    cls = nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(f"Missing {name}. Check your ComfyUI version and enabled KJNodes optimizations.")
    return cls.execute(*args)


def optimize(model, p):
    if p.get("external_model") is None and p["low_vram_attention"]:
        model = call("MiniMaxLowVRAMAttention", model, p["head_chunks"])[0]
    if p["chunk_feed_forward"]:
        model = call("MiniMaxChunkFeedForward", model, p["ffn_chunks"], p["seq_threshold"])[0]
    return model


def attach_preview(model, uid, p, source_frames, window=None):
    from .preview_override import _PreviewOverrideWrapper
    from comfy.patcher_extension import WrappersMP
    decoder = (installed("taeh3") or "none") if p["preview_decoder"] == "TAEH3" else "none"
    patched = model.clone()
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "reds_h3_override",
        _PreviewOverrideWrapper(p["preview_max_resolution"], str(uid), p["preview_jpeg_quality"],
                                p["suppress_default_preview"], p["preview_frames"], p["preview_fps"],
                                tiny_vae=decoder, source_frames=source_frames, window=window, refine=p.get("preview_refine", True)))
    return patched


class RedsOutpaint:
    CATEGORY = "Red's/MiniMax H3"
    FUNCTION = "run"
    RETURN_TYPES = ("VIDEO", "AUDIO", "FLOAT", "IMAGE", "LATENT")
    RETURN_NAMES = ("video", "audio", "fps", "images", "video_latent")
    OUTPUT_NODE = True
    DESCRIPTION = "Load Video, edit margins and run. H3 requires 24 fps."

    @classmethod
    def INPUT_TYPES(cls):
        return cls._schema()

    @staticmethod
    def _schema(compact=False):
        k = comfy.samplers.KSampler
        ceiling, backend = budget_info()
        schema = {"required": {
            "source_file": ("STRING", {"default": ""}),
            "left": integer(0, minimum=-8192), "right": integer(0, minimum=-8192),
            "top": integer(0, minimum=-8192), "bottom": integer(0, minimum=-8192), "feather_px": integer(32, 512), "feather_strength": integer(100, 100),
            "prompt": ("STRING", {"multiline": True, "default": """subject_definitions:
<Video 1> is the source video defining the scene, subjects, spatial geometry, visual appearance, camera movement and temporal structure.
summary:
Spatial video outpainting. Extend the original camera view beyond the existing frame boundaries, revealing the natural continuation of the same scene throughout the missing areas.
retention_analysis:
Preserve the original framing within the expanded canvas, subject identities, proportions, positions, actions, motion timing, camera trajectory, perspective, lighting, colors and visual style of <Video 1>.
detailed_description:
The expanded frame reveals previously unseen portions of the same continuous environment. Existing surfaces, structures, contours and partially visible objects extend naturally beyond the original frame boundaries according to their spatial geometry, depth and perspective. Generate new, spatially coherent scene content in the missing areas rather than repeating or mirroring existing image regions. Maintain consistent scale, depth relationships, occlusion, texture detail, lighting and exposure across the entire frame. The newly revealed environment remains temporally stable and follows the original camera movement with physically consistent motion and depth-dependent parallax. All original and extended regions form one seamless, continuous camera view throughout the video.
overall_soundscape:
Preserve the original soundscape of <Video 1>.
non_diegetic_music:
Preserve the original musical content, if present."""}),
            "model": choice("model"),
            "lora": choice("lora", True),
            "lora_strength": strength(),
            "turbo": ("BOOLEAN", {"default": True}),
            "turbo_lora": choice("turbo_lora", True),
            "turbo_strength": strength(),
            "turbo_steps": integer(12, 1000, 1), "normal_steps": integer(30, 1000, 1),
            "text_encoder": choice("text_encoder"),
            "video_vae": choice("video_vae"),
            "audio_vae": ("STRING", {"default": ""}),
            "sampler": (k.SAMPLERS, {"default": "euler_ancestral"}),
            "scheduler": (k.SCHEDULERS, {"default": "simple"}),
            "denoise": ("FLOAT", {"default": 1., "min": .01, "max": 1., "step": .01}),
            "seed": integer(2, 2**64-1),
            "low_vram_attention": ("BOOLEAN", {"default": "MiniMaxLowVRAMAttention" in nodes.NODE_CLASS_MAPPINGS}),
            "head_chunks": integer(8,56,1),
            "chunk_feed_forward": ("BOOLEAN", {"default": "MiniMaxChunkFeedForward" in nodes.NODE_CLASS_MAPPINGS}),
            "ffn_chunks": integer(8,64,1),
            "seq_threshold": ("INT", {"default":4096, "min":256, "max":262144, "step":256}),
            "sliding_window": ("BOOLEAN", {"default": False}),
            "window_frames": ("INT", {"default": 124, "min": 22, "max": 515, "step": 17}),
            "window_overlap": ("INT", {"default": 39, "min": 5, "max": 498, "step": 17}),
            "sequential_steps": integer(4,10000),
            "carry_frames": ("INT", {"default": 22, "min": 5, "max": 515, "step": 17}),
            "fuse_method": (["pyramid", "relative", "flat", "overlap-linear"],),
            "live_preview": ("BOOLEAN", {"default":True}),
            "preview_decoder": (["TAEH3","Latent RGB"],),
            "preview_frames": integer(12,1024,1),
            "preview_fps": integer(12,60,1),
            "preview_every": integer(1,100,1),
            "preview_max_resolution": integer(512,2048,0),
            "preview_jpeg_quality": integer(85,100,30),
            "suppress_default_preview": ("BOOLEAN", {"default":True}),
        }, "hidden": {"unique_id":"UNIQUE_ID", "graph":"PROMPT", "decode_requested": "BOOLEAN"}, "optional": {"custom_sampler": ("SAMPLER",), "custom_sigmas": ("SIGMAS",),
            "preview_refine": ("BOOLEAN", {"default": True}),
            "token_budget": ("INT", {"default": DEFAULT_BUDGET, "min": 1, "max": ceiling,
                                     "step": 1, "display": "slider"}),
            "external_model": ("MODEL",),
            "ref_image_1": ("IMAGE",), "ref_image_2": ("IMAGE",), "ref_image_3": ("IMAGE",),
        }}

        if compact:
            return schema
        for group in ("required", "optional"):
            for name, spec in schema[group].items():
                tip = TIPS[name]
                if name == "token_budget":
                    tip += f"\n{backend} · maximum {ceiling:,}".replace(",", " ")
                schema[group][name] = (spec[0], {**(spec[1] if len(spec) > 1 else {}), "tooltip": tip})
        return schema

    @classmethod
    def IS_CHANGED(cls, source_file, **kwargs):
        return video_path(source_file).stat().st_mtime_ns if source_file else None

    def run(self, source_file, unique_id=None, graph=None, decode_requested=False, **p):
        decode = str(unique_id) in decode_sources(graph) if graph else decode_requested
        margins = [p[k] for k in ("left", "right", "top", "bottom")]
        if max(margins) <= 0 and min(margins) < 0:
            # No holes to synthesize. Preserve the native temporal grid.
            from .h3_runtime.frame_grid import align_frame_count
            rgb, audio, fps = frames(source_file)
            left, right, top, bottom = margins
            n, h, w, _ = rgb.shape
            width, height = w + left + right, h + top + bottom
            if min(width, height) < 32 or width % 32 or height % 32:
                raise ValueError("Crop dimensions must be positive multiples of 32.")
            visible = rgb[:, -top:h+bottom, -left:w+right]
            extra = align_frame_count(n) - n
            if extra:
                visible = torch.cat((visible, visible[-1:].expand(extra,-1,-1,-1)))
            vae = nodes.VAELoader().load_vae(p["video_vae"])[0]
            video = {"samples": vae.encode(visible.contiguous())}
            del visible, rgb
            return media_outputs(video, audio, fps, n, vae, decode)
        with open_source(source_file, video_path(source_file), p.get("sliding_window"), frames) as source:
            return self._process(*source, unique_id, p, decode)

    def _process(self, rgb, audio, fps, unique_id, p, decode):
        if p["turbo"] and (p["turbo_lora"] == "None" or not p["turbo_strength"]):
            raise ValueError("Choose a Turbo LoRA and nonzero strength or disable Turbo.")
        clip = nodes.CLIPLoader().load_clip(p["text_encoder"], "minimax")[0]
        video_vae = nodes.VAELoader().load_vae(p["video_vae"])[0]
        images = [p[key] for key in ("ref_image_1", "ref_image_2", "ref_image_3")
                  if p.get(key) is not None]
        height = rgb.shape[1] + p["top"] + p["bottom"]
        width = rgb.shape[2] + p["left"] + p["right"]
        length, starts = plan_windows(len(rgb), width, height, clip, images, p)
        timeline = SourceTimeline(len(rgb)) if len(starts) > 1 else None
        picture_cache = {} if timeline is not None else None
        positive = []
        # Reserve the longest audio segment for all windows so even one
        # rounded audio row cannot change the guide resolution at a cut.
        audio_rows = (max(audio_length(timeline.total, length, start) for start in starts)
                      if timeline is not None else None)
        for index, start in enumerate(starts):
            comfy.model_management.throw_exception_if_processing_interrupted()
            chunk = rgb.read(start, length) if isinstance(rgb, WindowReader) else rgb[start:start+length]
            if timeline is not None:
                logging.info("H3 encoding context %d/%d, source frames %d-%d",
                             index+1, len(starts), start+1, start+len(chunk))
            cond, latent = self._condition(chunk, fps, clip, video_vae, images, p, picture_cache, audio_rows)
            if timeline is not None:
                if len(cond) != 1:
                    raise ValueError("Native H3 windows require one conditioning per source segment.")
                timeline.append(start, latent)
                del latent
            positive.extend(cond)
            del chunk, cond
        del clip, picture_cache
        if not decode:
            video_vae = None
        if isinstance(rgb, WindowReader):
            rgb.buffer = None
        model, sampler, sigmas = self._pipeline(p)
        window = None
        if timeline is not None:
            latent = timeline.finish()
            model, window = native_context(model, length, starts, p, len(sigmas)-1)
        sampled = self._sample((model, sampler, sigmas), positive, latent, p, unique_id, len(rgb), window)
        del model, positive, latent, timeline, sampler
        return outputs(sampled, audio, fps, len(rgb), video_vae, decode)

    @staticmethod
    def _condition(rgb, fps, clip, video_vae, images, p, picture_cache, audio_rows):
        padded, hole, alpha, protect = canvas(
            rgb, p["left"], p["right"], p["top"], p["bottom"],
            (p["feather_px"] * p["feather_strength"] + 50) // 100)
        plate = prepare_reframe_plate(padded, hole, fps, alpha, protect)
        del padded, hole, alpha, protect
        return condition(plate, clip, video_vae, p["prompt"], images,
                         p.get("token_budget", DEFAULT_BUDGET), picture_cache, audio_rows)

    @staticmethod
    def _pipeline(p):
        external = p.get("external_model")
        if external is None:
            if p["model"] in ("", "None"):
                raise ValueError("Select a MiniMax H3 model or connect external_model.")
            model = nodes.UNETLoader().load_unet(p["model"], "default")[0]
        else:
            model = external.clone()
        if p["lora"] != "None":
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, p["lora"], p["lora_strength"])[0]
        if p["turbo"]:
            path = folder_paths.get_full_path_or_raise("loras", p["turbo_lora"])
            model, _ = load_minimax_h3_lora_model(model, path, p["turbo_strength"])
        steps = p["turbo_steps" if p["turbo"] else "normal_steps"]
        sigmas = p.get("custom_sigmas")
        if sigmas is None:
            sigmas = call("BasicScheduler", model, p["scheduler"], steps, p["denoise"])[0]
        sampler = p.get("custom_sampler")
        if sampler is None:
            sampler = call("KSamplerSelect", p["sampler"])[0]
        model = optimize(model, p)
        return model, sampler, sigmas

    @staticmethod
    def _sample(pipeline, positive, latent, p, unique_id, frame_count, window):
        model, sampler, sigmas = pipeline
        if p["live_preview"]:
            model = attach_preview(model, unique_id, p, frame_count, window)
        guider = call("BasicGuider", model, positive)[0]
        noise = call("RandomNoise", p["seed"])[0]
        if p["live_preview"] or p.get("headless"):
            extra = (window[0]-1)*window[1] if window else 0
            bar = comfy.utils.ProgressBar(len(sigmas)-1 + extra)
            def progress(step, x0, x, total):
                bar.update_absolute(step+1,total)
            samples = guider.sample(noise.generate_noise(latent), latent["samples"], sampler, sigmas,
                                    denoise_mask=latent.get("noise_mask"), callback=progress,
                                    disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise.seed)
            sampled = dict(latent, samples=samples.to(comfy.model_management.intermediate_device()))
        else:
            sampled = call("SamplerCustomAdvanced", noise, guider, sampler, sigmas, latent)[0]
        return sampled


from .agent import AGENT, AgentOutpaint, plan

if server is not None:
    server.routes.post("/reds_outpaint/plan")(plan)

NODE_CLASS_MAPPINGS = {AGENT: AgentOutpaint}
NODE_DISPLAY_NAME_MAPPINGS = {AGENT: "MiniMax H3 Video Outpainting (Agent)"}
if not AGENT_ONLY:
    NODE_CLASS_MAPPINGS[NAME] = RedsOutpaint
    NODE_DISPLAY_NAME_MAPPINGS[NAME] = NAME
    WEB_DIRECTORY = "./web"
