"""Short-lived CPU-only decoder. ComfyUI runs this file with its own Python."""
import json
import os
from pathlib import Path
import sys
from types import ModuleType


def main():
    root = Path(__file__).resolve().parent
    sys.path.insert(0,sys.argv[1])
    sys.argv[:] = [sys.argv[0],"--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import torch
    torch.set_num_threads(min(12,max(1,(os.cpu_count() or 1)//2)))
    torch.set_default_device("cpu")
    import comfy.latent_formats
    from safetensors.torch import load_file
    import base64
    package = ModuleType("reds_worker")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    from reds_worker import preview_override as preview
    from reds_worker.tiny_vae import TinyVAEDecoder
    opts = json.load(sys.stdin)
    with torch.inference_mode():
        cpu = torch.device("cpu")
        x = torch.load(opts["path"],weights_only=True,map_location=cpu).float()
        delta = None
        if opts["previous"] and Path(opts["previous"]).exists():
            old = torch.load(opts["previous"],weights_only=True,map_location=cpu).float()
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
            data, _, _ = preview._encode_animated_webp([frame],opts["fps"],opts["quality"],opts["limit"])
            if data:
                print("REDS_FRAME", data, flush=True)
        picks = None
        if not opts.get("refine", True):
            count = preview.preview_count(opts["source_frames"], opts["fps"])
            picks = preview._preview_indices(count, x.shape[2], opts["budget"])
        frames = preview.timed_frames(x,opts["source_frames"],opts["fps"],decoder,
                                     comfy.latent_formats.MiniMaxH3Video,opts["limit"],
                                     on_first=emit_first if opts.get("poster") else None, indices=picks)
        del x, decoder
        encoded,w,h = preview._encode_animated_webp(frames,opts["fps"],opts["quality"],
                                                   opts["limit"],round(opts["source_frames"]*1000/24))
        del frames
        if not encoded or torch.cuda.is_initialized():
            raise RuntimeError("CPU preview failed or unexpectedly initialized CUDA")
        output = Path(opts["output"])
        stage = output.with_suffix(".partial")
        stage.write_bytes(base64.b64decode(encoded))
        stage.replace(output)
        print("REDS_RESULT", json.dumps(dict(w=w,h=h,delta=delta,cuda_initialized=torch.cuda.is_initialized())))


if __name__ == "__main__":
    main()
