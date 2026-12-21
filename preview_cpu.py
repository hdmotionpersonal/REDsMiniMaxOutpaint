"""CPU fallback in the existing preview thread. No process-wide device changes."""
import torch
from safetensors.torch import load_file
import comfy.latent_formats
from .tiny_vae import TinyVAEDecoder


@torch.inference_mode()
def decode(opts, fps, previous, poster, cancelled):
    from . import preview_override as preview

    with torch.device("cpu"):
        cpu = torch.device("cpu")
        x = torch.load(opts["path"],weights_only=True,map_location=cpu).float()
        delta = None
        if previous and previous.exists():
            old = torch.load(previous,weights_only=True,map_location=cpu).float()
            delta = (old.mul_(opts["scale"]).sub_(x).norm()/x.numel()**0.5).item()
            del old
        decoder = None
        if opts["weights"]:
            try:
                decoder = TinyVAEDecoder(load_file(opts["weights"],device="cpu"),device=cpu,dtype=torch.float32)
                decoder.model.to(memory_format=torch.channels_last)
            except (OSError, RuntimeError, KeyError, ValueError):
                decoder = None  # Keep preview available via Latent RGB.
        def emit_first(frame):
            data, _, _ = preview._encode_animated_webp([frame],fps,opts["quality"],opts["limit"])
            if data:
                poster(data)
        picks = None
        if not opts.get("refine", True):
            count = preview.preview_count(opts["source_frames"], fps)
            picks = preview._preview_indices(count, x.shape[2], opts["budget"])
        frames = preview.timed_frames(x,opts["source_frames"],fps,decoder,
                                     comfy.latent_formats.MiniMaxH3Video,opts["limit"],
                                     on_first=emit_first if poster else None, indices=picks, cancelled=cancelled)
        del x, decoder
        if frames is None or (cancelled and cancelled()):
            return None
        info = preview._write_preview(opts, fps, frames, delta)
        info["cuda_initialized"] = False
        return info
