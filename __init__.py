"""Red'sMiniMaxOutpaint — ComfyUI node."""
import asyncio
import base64
import io
from PIL import Image
import logging
import uuid
import latent_preview
import comfy.latent_formats
import comfy.model_management
import comfy.utils
import sys
import cv2
from aiohttp import web
from pathlib import Path

import torch
from comfy_api.latest import InputImpl
import folder_paths
import nodes
import comfy.samplers


NAME = "Red'sMiniMaxOutpaint"


def choice(group, preferred, optional=False):
    files = folder_paths.get_filename_list(group)
    found = next((f for f in files if Path(f).name == preferred), None)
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


def outputs(sampled, audio, fps):
    from comfy_extras.nodes_lt import LTXVSeparateAVLatent
    video = LTXVSeparateAVLatent.execute(sampled)[0]
    return video, audio, float(fps)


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


server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
if server is not None:
    server.routes.get("/reds_outpaint/frame")(preview)


def canvas(rgb, left, right, top, bottom, feather):
    n, h, w, _ = rgb.shape
    H, W = h + top + bottom, w + left + right
    if H % 32 or W % 32 or not any((left, right, top, bottom)):
        raise ValueError(f"Add space and align canvas {W} × {H} to 32 px with Snap.")
    src = rgb.detach().to(device="cpu", dtype=torch.float32)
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
        raise RuntimeError(f"Missing {name}. Install H3 Audio T8 and ComfyUI-KJNodes.")
    return cls.execute(*args)


def optimize(model, p):
    if p["low_vram_attention"]:
        model = call("MiniMaxLowVRAMAttention", model, p["head_chunks"])[0]
    if p["chunk_feed_forward"]:
        model = call("MiniMaxChunkFeedForward", model, p["ffn_chunks"], p["seq_threshold"])[0]
    return model


def tiny_decoder():
    from comfy.taesd.taesd import Block, Clamp, conv
    from torch.nn import Sequential, ReLU, Upsample
    path = folder_paths.get_full_path_or_raise("vae_approx", "taeh3.safetensors")
    state = comfy.utils.load_torch_file(path, safe_load=True)
    # Flat 24-channel TAEH3 with four spatial upscales.
    layers = [Clamp(), conv(24,96), ReLU()]
    for width, out, depth in [(96,96,3),(96,96,3),(96,64,3),(64,64,2)]:
        layers.append(Block(width,out))
        layers.extend(Block(out,out) for _ in range(depth-1))
        layers.extend([Upsample(scale_factor=2),conv(out,out,bias=False)])
    decoder = Sequential(*layers, Block(64,64),conv(64,3))
    decoder.load_state_dict({k.removeprefix("decoder."):v for k,v in state.items()})
    return decoder.eval()


@torch.inference_mode()
def render_preview(video, p, decoder=None, destination=None):
    # Only read selected video tokens. Never modify the joint sampler tensor.
    n = video.shape[2]
    indices = torch.linspace(0, n-1, min(n,p["preview_frames"])).round().long()
    selected = video[0].index_select(1, indices.to(video.device)).transpose(0,1)
    limit = p["preview_max_resolution"]
    if decoder is None:
        lf = comfy.latent_formats.MiniMaxH3Video
        x = selected.movedim(1,-1).cpu().float()
        rgb = (x @ torch.tensor(lf.latent_rgb_factors) + torch.tensor(lf.latent_rgb_factors_bias) + 1) / 2
    else:
        # Independent stills avoid retaining a full-resolution clip on the GPU.
        size = max(selected.shape[-2:])
        if limit and size*16 > limit:
            selected = torch.nn.functional.interpolate(selected.float(), size=[
                max(1, round(d*limit/(16*size))) for d in selected.shape[-2:]], mode="area")
        x = selected.to(next(decoder.parameters()))
        rgb = torch.cat([decoder(f[None]).float().cpu() for f in x]).movedim(1,-1)
    pictures = []
    for frame in rgb.mul(255).clamp_(0,255).byte().numpy():
        h,w = frame.shape[:2]
        if limit and max(h,w) > limit:
            scale = limit/max(h,w)
            frame = cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
        pictures.append(Image.fromarray(frame))
    times = [round(i*1000/p["preview_fps"]) for i in range(len(pictures)+1)]
    with io.BytesIO() as stream:
        pictures[0].save(stream, format="WEBP", save_all=True,
                         append_images=pictures[1:], loop=0, method=2,
                         duration=[b-a for a,b in zip(times,times[1:])],
                         quality=p["preview_jpeg_quality"])
        data = stream.getvalue()
    if destination is not None:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        except OSError:
            logging.warning("Could not save H3 WebP preview", exc_info=True)
    return base64.b64encode(data).decode("ascii")


def sample_live(guider, noise, sampler, sigmas, latent, uid, p):
    total = len(sigmas)-1
    bar = comfy.utils.ProgressBar(total)
    native = None if p["suppress_default_preview"] else latent_preview.prepare_callback(guider.model_patcher, total)
    run_id = uuid.uuid4().hex
    directory = Path(folder_paths.get_output_directory()) / "reds_outpaint" / "previews" / run_id
    client = getattr(server, "client_id", None)
    decoder = None
    if p["preview_decoder"] == "TAEH3":
        try:
            decoder = tiny_decoder().to(guider.model_patcher.load_device)
        except Exception:
            logging.warning("TAEH3 unavailable, using Latent RGB", exc_info=True)

    def callback(step, x0, x, steps):
        nonlocal decoder
        if native:
            native(step,x0,x,steps)
        else:
            bar.update_absolute(step+1,steps)
        try:
            video = x0.unbind()[0] if x0.is_nested else x0
            if video.ndim != 5:
                shapes = [part.shape for part in latent["samples"].unbind()]
                video = comfy.utils.unpack_latents(video, shapes)[0]
            destination = directory / f"step_{step+1:04d}.webp"
            webp = render_preview(video,p,decoder,destination)
            if not client:
                return
            server.send_sync("reds.h3.preview", {
                "id": str(uid), "run": run_id, "step": step+1, "total": steps,
                "fps": p["preview_fps"], "webp": webp,
                "decoder": "TAEH3" if decoder is not None else "Latent RGB"}, client)
        except comfy.model_management.InterruptProcessingException:
            raise
        except Exception:
            decoder = None
            logging.warning("H3 live preview skipped",exc_info=True)

    sampled = guider.sample(noise.generate_noise(latent), latent["samples"], sampler, sigmas,
                            denoise_mask=latent.get("noise_mask"), callback=callback,
                            disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise.seed)
    result = dict(latent)
    result.pop("downscale_ratio_spacial",None)
    result.pop("downscale_ratio_temporal",None)
    result["samples"] = sampled.to(comfy.model_management.intermediate_device())
    return result


class RedsOutpaint:
    CATEGORY = "Red's/MiniMax H3"
    FUNCTION = "run"
    RETURN_TYPES = ("LATENT", "AUDIO", "FLOAT")
    RETURN_NAMES = ("video_latent", "audio", "fps")
    OUTPUT_NODE = True
    DESCRIPTION = "Load Video, edit margins and run. H3 requires 24 fps."

    @classmethod
    def INPUT_TYPES(cls):
        k = comfy.samplers.KSampler
        return {"required": {
            "source_file": ("STRING", {"default": ""}),
            "left": integer(0), "right": integer(320),
            "top": integer(0), "bottom": integer(0), "feather_px": integer(32, 512), "feather_strength": integer(100, 100),
            "prompt": ("STRING", {"multiline": True, "default":
                "Seamlessly extend <Video 1> into the missing areas. Match perspective, motion, lighting and texture."}),
            "model": choice("diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
            "lora": choice("loras", "ReFrameVideo-H3-LoRA-v1.safetensors", True),
            "lora_strength": strength(),
            "turbo": ("BOOLEAN", {"default": True}),
            "turbo_lora": choice("loras", "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_20_bf16.safetensors", True),
            "turbo_strength": strength(),
            "turbo_steps": integer(12, 1000, 1), "normal_steps": integer(30, 1000, 1),
            "sampler": (k.SAMPLERS, {"default": "euler_ancestral"}),
            "scheduler": (k.SCHEDULERS, {"default": "simple"}),
            "denoise": ("FLOAT", {"default": 1., "min": .01, "max": 1., "step": .01}),
            "seed": integer(2, 2**64-1),
            "reference_width": ("INT", {"default": 984, "min": 32, "max": 8192, "step": 2}),
            "text_encoder": choice("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
            "video_vae": choice("vae", "minimax_h3_video_vae_fp16.safetensors"),
            "audio_vae": choice("vae", "minimax_h3_audio_vae_fp32.safetensors"),
            "low_vram_attention": ("BOOLEAN", {"default": "MiniMaxLowVRAMAttention" in nodes.NODE_CLASS_MAPPINGS}),
            "head_chunks": integer(8,56,1),
            "chunk_feed_forward": ("BOOLEAN", {"default": "MiniMaxChunkFeedForward" in nodes.NODE_CLASS_MAPPINGS}),
            "ffn_chunks": integer(8,64,1),
            "seq_threshold": ("INT", {"default":4096, "min":256, "max":262144, "step":256}),
            "live_preview": ("BOOLEAN", {"default":True}),
            "preview_decoder": (["TAEH3","Latent RGB"],),
            "preview_frames": integer(12,128,1),
            "preview_fps": integer(12,60,1),
            "preview_every": integer(1,100,1),
            "preview_max_resolution": integer(512,2048,0),
            "preview_jpeg_quality": integer(85,100,30),
            "suppress_default_preview": ("BOOLEAN", {"default":True}),
        }, "hidden": {"unique_id":"UNIQUE_ID"}, "optional": {"custom_sampler": ("SAMPLER",), "custom_sigmas": ("SIGMAS",)}}

    @classmethod
    def IS_CHANGED(cls, source_file, **kwargs):
        return video_path(source_file).stat().st_mtime_ns if source_file else None

    def run(self, source_file, unique_id=None, **p):
        rgb, audio, fps = frames(source_file)
        if p["turbo"] and (p["turbo_lora"] == "None" or not p["turbo_strength"]):
            raise ValueError("Choose a Turbo LoRA and nonzero strength or disable Turbo.")
        padded, hole, alpha, protect = canvas(
            rgb, p["left"], p["right"], p["top"], p["bottom"],
            (p["feather_px"] * p["feather_strength"] + 50) // 100)
        plate = call("MiniMaxH3ReFramePlateT8", padded, hole, fps, alpha, protect)[0]
        del padded, hole, alpha, protect
        clip = nodes.CLIPLoader().load_clip(p["text_encoder"], "minimax")[0]
        vae = nodes.VAELoader().load_vae
        cond = call("MiniMaxH3ReFrameConditionT8", plate, clip, vae(p["video_vae"])[0],
                    vae(p["audio_vae"])[0], p["prompt"], p["reference_width"])
        positive, latent = cond[0], cond[1]
        del clip, plate, cond
        model = nodes.UNETLoader().load_unet(p["model"], "default")[0]
        if p["lora"] != "None":
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, p["lora"], p["lora_strength"])[0]
        if p["turbo"]:
            model = call("MiniMaxH3LoRACompatibilityLoaderT8Advanced", model,
                         p["turbo_lora"], p["turbo_strength"], "legacy_tensor_only", "legacy")[0]
        steps = p["turbo_steps" if p["turbo"] else "normal_steps"]
        sigmas = p.get("custom_sigmas")
        if sigmas is None:
            sigmas = call("BasicScheduler", model, p["scheduler"], steps, p["denoise"])[0]
        sampler = p.get("custom_sampler")
        if sampler is None:
            sampler = call("KSamplerSelect", p["sampler"])[0]
        model = optimize(model, p)
        guider = call("BasicGuider", model, positive)[0]
        noise = call("RandomNoise", p["seed"])[0]
        if p["live_preview"]:
            sampled = sample_live(guider, noise, sampler, sigmas, latent, unique_id, p)
        else:
            sampled = call("SamplerCustomAdvanced", noise, guider, sampler, sigmas, latent)[0]
        return outputs(sampled, audio, fps)


NODE_CLASS_MAPPINGS = {NAME: RedsOutpaint}
NODE_DISPLAY_NAME_MAPPINGS = {NAME: NAME}
WEB_DIRECTORY = "./web"


