"""Red'sMiniMaxOutpaint — ComfyUI node."""
import uuid
from pathlib import Path

import torch
from PIL import Image
import folder_paths
import nodes
import comfy.samplers
import comfy.model_management
from comfy_execution.graph_utils import ExecutionBlocker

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


def frames(video=None, images=None, fps=24):
    if (video is None) == (images is None):
        raise ValueError("Connect exactly one input: VIDEO or IMAGE.")
    if video is not None:
        fps = float(video.get_frame_rate())
        images = video.get_components().images
    if images.ndim != 4 or images.shape[-1] < 3 or not len(images):
        raise ValueError("Expected a nonempty RGB image batch.")
    return images[..., :3], fps


def preview(rgb, fps):
    n, h, w, _ = rgb.shape
    key = uuid.uuid4().hex
    directory = Path(folder_paths.get_temp_directory()) / "reds_outpaint" / key
    directory.mkdir(parents=True)
    for i, frame in enumerate(rgb):
        comfy.model_management.throw_exception_if_processing_interrupted()
        image = Image.fromarray(frame.detach().mul(255).clamp_(0, 255).byte().cpu().numpy())
        image.thumbnail((960, 540))
        image.save(directory / f"{i}.jpg", quality=85)
    return {"key": key, "frames": n, "width": w, "height": h, "fps": fps}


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


class RedsOutpaint:
    CATEGORY = "Red's/MiniMax H3"
    FUNCTION = "run"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("av_latent",)
    OUTPUT_NODE = True
    DESCRIPTION = "Connect VIDEO or IMAGE. Run Preview once, edit margins, switch to Sample and run."

    @classmethod
    def INPUT_TYPES(cls):
        k = comfy.samplers.KSampler
        return {"required": {
            "mode_select": (["Preview", "Sample"],),
            "left": integer(0), "right": integer(320),
            "top": integer(0), "bottom": integer(0), "feather_px": integer(32, 512), "feather_strength": integer(100, 100),
            "fps": ("FLOAT", {"default": 24., "min": .01, "max": 240.}),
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
        }, "optional": {"video": ("VIDEO",), "images": ("IMAGE",),
                         "custom_sampler": ("SAMPLER",), "custom_sigmas": ("SIGMAS",)}}

    def run(self, mode_select, video=None, images=None, fps=24, **p):
        rgb, fps = frames(video, images, fps)
        if mode_select == "Preview":
            return {"ui": {"reds_preview": [preview(rgb, fps)]},
                    "result": (ExecutionBlocker(None),)}
        if fps != 24:
            raise ValueError(f"H3 ReFrame requires 24 fps, received {fps}.")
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
        model = call("MiniMaxLowVRAMAttention", model, 8)[0]
        model = call("MiniMaxChunkFeedForward", model, 8, 4096)[0]
        guider = call("BasicGuider", model, positive)[0]
        noise = call("RandomNoise", p["seed"])[0]
        return (call("SamplerCustomAdvanced", noise, guider, sampler, sigmas, latent)[0],)


NODE_CLASS_MAPPINGS = {NAME: RedsOutpaint}
NODE_DISPLAY_NAME_MAPPINGS = {NAME: NAME}
WEB_DIRECTORY = "./web"


