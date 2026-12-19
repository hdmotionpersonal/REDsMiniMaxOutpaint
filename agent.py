"""Compact API front end to the shared H3 pipeline."""
import asyncio
import json
import re
from pathlib import Path

from aiohttp import web
from comfy_api.latest import InputImpl
import nodes

from . import RedsOutpaint, video_path
from .model_downloads import CATALOG

AGENT = "MiniMaxH3VideoOutpaint"
SIDES = ("left", "right", "top", "bottom")
FILES = ("model", "video_vae", "text_encoder", "lora", "turbo_lora")
OPTIONS = set(FILES) | set("""
feather_px feather_strength lora_strength turbo turbo_strength sampler scheduler denoise
low_vram_attention head_chunks chunk_feed_forward ffn_chunks seq_threshold token_budget
sliding_window window_frames window_overlap sequential_steps carry_frames fuse_method
""".split())


def layout(w, h, canvas):
    if not isinstance(canvas, str) or len(canvas) > 64 or min(w, h) <= 0:
        raise ValueError("Expected a video and a canvas such as 16:9, 1312x736 or 0,320,0,0")
    shape = re.fullmatch(r"([1-9]\d*)([:x])([1-9]\d*)", canvas)
    if shape:
        a, b = int(shape[1]), int(shape[3])
        if shape[2] == ":":
            # Keep the limiting dimension. Round only the expanded axis to nearest.
            W, H = (w+31)//32*32, (h+31)//32*32
            if W*b < H*a:
                W = max(W, (H*a+16*b)//(32*b)*32)
            else:
                H = max(H, (W*b+16*a)//(32*a)*32)
        else:
            W, H = a, b
        dx, dy = W-w, H-h
        margins = (dx//2, dx-dx//2, dy//2, dy-dy//2)
    elif re.fullmatch(r"\d+(,\d+){3}", canvas):
        margins = tuple(map(int, canvas.split(",")))
        W, H = w+sum(margins[:2]), h+sum(margins[2:])
    else:
        raise ValueError("Use W:H, WxH or left,right,top,bottom in pixels")
    if min(margins) < 0 or max(margins) > 8192 or W%32 or H%32:
        raise ValueError("Keep the source in frame, use 0..8192 per side and align both dimensions to 32")
    if not any(margins):
        raise ValueError("Canvas already fits. Specify a larger size or add padding")
    return [W, H], dict(zip(SIDES, margins))


def validate(key, value, spec):
    kind = spec[0]
    meta = spec[1] if len(spec) > 1 else {}
    if isinstance(kind, (list, tuple)):
        if value not in kind:
            raise ValueError(f"Unavailable {key}: {value}")
    elif kind == "BOOLEAN":
        if type(value) is not bool:
            raise ValueError(f"{key} requires a boolean")
    elif kind in ("FLOAT", "INT"):
        types = (int,) if kind == "INT" else (int, float)
        if type(value) not in types or not meta["min"] <= value <= meta["max"]:
            raise ValueError(f"{key} must be {kind} in {meta['min']}..{meta['max']}")


def prepare(source_file, canvas, prompt="", seed=2, options="{}"):
    if not isinstance(source_file, str) or not isinstance(prompt, str) or not isinstance(options, str):
        raise ValueError("source_file, prompt and options must be strings")
    if Path(source_file).is_absolute() or ".." in Path(source_file).parts:
        raise ValueError("Use a path relative to ComfyUI/input")
    try:
        path = video_path(source_file)
    except ValueError:
        raise ValueError("Video not found under ComfyUI/input or unsupported file extension") from None
    video = InputImpl.VideoFromFile(str(path))
    if video.get_frame_rate() != 24:
        raise ValueError("Expected 24 fps")
    w, h = video.get_dimensions()
    size, margins = layout(w, h, canvas)
    opts = json.loads(options)
    if not isinstance(opts, dict):
        raise ValueError("Expected a JSON object for options")
    unknown = sorted(opts.keys() - OPTIONS - {"steps"})
    if unknown:
        raise ValueError("Unknown options: " + ", ".join(unknown))
    schema = RedsOutpaint._schema(compact=True)
    specs = dict(schema["required"], token_budget=schema["optional"]["token_budget"])
    p = {k: spec[1].get("default") for k, spec in specs.items() if k in OPTIONS and len(spec) > 1}
    p.update(margins, live_preview=False, headless=True, seed=seed, fuse_method="pyramid",
             prompt=specs["prompt"][1]["default"], turbo_steps=specs["turbo_steps"][1]["default"],
             normal_steps=specs["normal_steps"][1]["default"])
    validate("seed", seed, specs["seed"])
    if prompt.strip():
        p["prompt"] = prompt
    step_key = "turbo_steps" if opts.get("turbo", True) else "normal_steps"
    if "steps" in opts:
        validate(step_key, opts["steps"], specs[step_key])
        p[step_key] = opts.pop("steps")
    for key, value in opts.items():
        validate(key, value, specs[key])
        p[key] = value
    missing = []
    for key in FILES:
        if key == "turbo_lora" and not p["turbo"]:
            continue
        expected = CATALOG[key][2]
        if key not in opts and Path(p[key]).name != expected:
            missing.append(expected)
    if missing:
        raise ValueError("Missing models: " + ", ".join(missing))
    if p["turbo"] and (p["turbo_lora"] == "None" or not p["turbo_strength"]):
        raise ValueError("Turbo needs an active turbo_lora")
    for key, cls in (("low_vram_attention", "MiniMaxLowVRAMAttention"),
                     ("chunk_feed_forward", "MiniMaxChunkFeedForward")):
        if p[key] and cls not in nodes.NODE_CLASS_MAPPINGS:
            raise ValueError(f"Missing {cls} for {key}")
    return p, dict(source=[w,h], canvas=size, margins=margins, fps=24, seed=seed,
                   turbo=p["turbo"], steps=p[step_key], sliding_window=p["sliding_window"])


async def plan(request):
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        _, summary = await asyncio.to_thread(prepare, **data)
        return web.json_response(summary)
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        return web.json_response({"error": str(exc)}, status=400)


class AgentOutpaint:
    CATEGORY = "video/outpainting"
    DESCRIPTION = "Extend video borders with MiniMax H3. Supply a 24 fps input file and ratio, size or padding."
    FUNCTION = "run"
    RETURN_TYPES = RedsOutpaint.RETURN_TYPES
    RETURN_NAMES = RedsOutpaint.RETURN_NAMES
    IS_CHANGED = RedsOutpaint.IS_CHANGED

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source_file": ("STRING",), "canvas": ("STRING", {"default":"16:9"})},
                "optional": {"prompt": ("STRING", {"default":""}),
                             "seed": ("INT", {"default":2, "min":0, "max":2**64-1}),
                             "options": ("STRING", {"default":"{}"}),
                             **{f"ref_image_{i}": ("IMAGE",) for i in range(1,4)}},
                "hidden": {"unique_id":"UNIQUE_ID", "graph":"PROMPT", "decode_requested":"BOOLEAN"}}

    def run(self, source_file, canvas, prompt="", seed=2, options="{}", unique_id=None,
            graph=None, decode_requested=False, ref_image_1=None, ref_image_2=None, ref_image_3=None):
        p, _ = prepare(source_file, canvas, prompt, seed, options)
        return RedsOutpaint().run(source_file, unique_id, graph, decode_requested,
                                  ref_image_1=ref_image_1, ref_image_2=ref_image_2,
                                  ref_image_3=ref_image_3, **p)
