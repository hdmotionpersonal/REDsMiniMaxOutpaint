# SPDX-License-Identifier: GPL-3.0-only
"""File-backed VIDEO adapter for a controlled MiniMax H3 pilot."""
from pathlib import Path
import json
import folder_paths
import nodes

RATIOS = ["16:9", "9:16", "1:1", "4:5", "4:3", "21:9"]


class RedsFramePilot:
    CATEGORY = "video/outpainting"
    FUNCTION = "render"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",),
            "aspect": (RATIOS,),
            "direction": ("STRING", {"default": "", "multiline": True}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
        }, "optional": {"reference": ("IMAGE",)}}

    def render(self, video, aspect, direction="", seed=42, reference=None):
        kind = nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3VideoOutpaint")
        if not kind:
            raise ValueError("Install RedsMiniMaxOutpaint 1.1 with its agent node.")
        path = video.get_stream_source()
        if not isinstance(path, (str, Path)):
            raise ValueError("Use a file-backed LoadVideo input.")
        root = Path(folder_paths.get_input_directory()).resolve()
        clip = Path(path).resolve()
        if not clip.is_relative_to(root) or not clip.is_file() or clip.stat().st_size > 100*1024**2:
            raise ValueError("Use an input file up to 100 MiB.")
        if aspect not in RATIOS or len(direction) > 600 or video.get_frame_rate() != 24:
            raise ValueError("Select a preset, supply a 24 fps clip and keep direction under 601 characters.")
        w, h = video.get_dimensions()
        if min(w,h) < 128 or max(w,h) > 1536 or not 5 <= video.get_frame_count() <= 120:
            raise ValueError("Pilot accepts 5 to 120 frames and 128 to 1536 pixels per source edge.")
        a,b = map(int, aspect.split(":"))
        W,H = (w+31)//32*32,(h+31)//32*32
        if W*b < H*a:
            W = max(W,(H*a+16*b)//(32*b)*32)
        else:
            H = max(H,(W*b+16*a)//(32*a)*32)
        if (w,h)==(W,H):
            raise ValueError("This clip already fits. Choose a different aspect.")
        if W*H > 1100000 or max(W,H) > 1536:
            raise ValueError(f"Requested {W}x{H} exceeds the pilot limit. Supply a smaller source.")
        if reference is not None and (reference.shape[0] != 1 or reference.shape[1]*reference.shape[2] > 4096**2):
            raise ValueError("Use one reference up to 16 MP.")
        prompt = ""
        if reference is not None or direction.strip():
            prompt = ("Extend the scene in <Video 1> into the missing regions. Keep the source composition, "
                      "subject identity, action timing, lens, camera motion and lighting. Continue surfaces "
                      "with coherent geometry and parallax. Avoid mirroring, repeated people and text. ")
            if reference is not None:
                prompt += "Use <Picture 1> to guide only the newly revealed area. "
            prompt += direction.strip()
        result = kind().run(source_file=clip.relative_to(root).as_posix(), canvas=f"{W}x{H}",
                            seed=seed, prompt=prompt, ref_image_1=reference, decode_requested=True,
                            options=json.dumps(dict(turbo=True,steps=12,token_budget=85000,
                                                    sliding_window=False,low_vram_attention=False,
                                                    chunk_feed_forward=False)))
        return (result[0],)


NODE_CLASS_MAPPINGS = {"RedsFramePilot": RedsFramePilot}
NODE_DISPLAY_NAME_MAPPINGS = {"RedsFramePilot": "Red's Reframe | MiniMax H3"}
