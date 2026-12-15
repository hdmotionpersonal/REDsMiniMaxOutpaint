# Adapted 2026-12-13 from kijai/ComfyUI-KJNodes ab72eda7ffad6280422d71ab7d54d3fb87c0ba18, GPL-3.0. See THIRD_PARTY.md.
import base64
from contextlib import nullcontext
from collections import OrderedDict
import os
import subprocess
import sys
import json
from concurrent.futures import ThreadPoolExecutor
import io as pyio
import logging
import threading
import time

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths
from PIL import Image, ImageOps

from .tiny_vae import load_tiny_vae_decoder

from pathlib import Path
import uuid
PromptServer = None
if __package__ != "reds_worker":
    try:
        from server import PromptServer
    except ImportError:
        pass

def _decode_video_frames_l2rgb(x0, latent_format, max_frames, stride=1):
    # Bulk-blocking GPU→CPU copy (not per-frame non_blocking) avoids torn frames at high res.
    if x0.ndim != 5:
        return []
    rgb_factors = getattr(latent_format, "latent_rgb_factors", None)
    if rgb_factors is None:
        return []
    try:
        reshape = getattr(latent_format, "latent_rgb_factors_reshape", None)
        if reshape is not None:
            x0 = reshape(x0)
        bias = getattr(latent_format, "latent_rgb_factors_bias", None)
        factors = torch.tensor(rgb_factors, device=x0.device, dtype=x0.dtype).transpose(0, 1)
        bias_t = torch.tensor(bias, device=x0.device, dtype=x0.dtype) if bias is not None else None
        x = x0[0]
        if stride > 1:
            x = x[:, ::stride]
        t_total = x.shape[1]
        if max_frames > 0 and max_frames < t_total:
            indices = np.linspace(0, t_total - 1, max_frames).round().astype(int).tolist()
            x = x[:, indices]
        x = x.movedim(0, -1)
        rgb = torch.nn.functional.linear(x, factors, bias=bias_t)
        rgb.add_(1.0).mul_(127.5).clamp_(0, 255)
        rgb_cpu = rgb.to(torch.uint8).cpu().numpy()
        return [Image.fromarray(rgb_cpu[i]) for i in range(rgb_cpu.shape[0])]
    except Exception:
        return []


def _encode_animated_webp(frames, fps, quality, max_res, duration_ms=None):
    if not frames:
        return None, 0, 0
    pil_frames = []
    for f in frames:
        pf = _as_pil(f)
        if pf.mode != "RGB":
            pf = pf.convert("RGB")
        if max_res and max_res > 0 and (pf.width > max_res or pf.height > max_res):
            pf = ImageOps.contain(pf, (max_res, max_res), Image.LANCZOS)
        pil_frames.append(pf)
    length = len(pil_frames)
    total_ms = duration_ms or round(length * 1000 / fps)
    boundaries = [round(i * total_ms / length) for i in range(length+1)]
    durations = [max(1,b-a) for a,b in zip(boundaries,boundaries[1:])]
    buf = pyio.BytesIO()
    try:
        pil_frames[0].save(
            buf,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations if length>1 else durations[0],
            loop=0,
            quality=quality,
            method=4,
        )
    except Exception as e:
        logging.warning(f"Animated WebP encode failed: {e}")
        return None, 0, 0
    return base64.b64encode(buf.getvalue()).decode("ascii"), pil_frames[0].width, pil_frames[0].height


def _contain_size(w, h, max_res):
    # ImageOps.contain sizing, rounded down to even so the yuv420p encode never needs a second resize;
    # frames that already fit stay at native size
    if not max_res or max_res <= 0 or (w <= max_res and h <= max_res):
        return w, h
    if w >= h:
        tw, th = max_res, round(h / w * max_res)
    else:
        tw, th = round(w / h * max_res), max_res
    return max(2, tw & ~1), max(2, th & ~1)


def _frames_to_arrays(frames, max_res, budget_bytes=256 << 20):
    # [T, 3, H, W] on the CPU -> [H, W, 3] uint8 arrays at the preview size. One antialiased tensor
    # resize per chunk replaces a LANCZOS pass per frame in PIL, which dominated the preview latency
    # on long clips; the chunk follows a byte budget so peak RAM stays flat across resolutions
    h, w = frames.shape[-2:]
    tw, th = _contain_size(w, h, max_res)
    resize = (tw, th) != (w, h)
    chunk = max(1, budget_bytes // (3 * h * w * 4))
    out = []
    for i in range(0, frames.shape[0], chunk):
        x = frames[i:i + chunk]
        if x.dtype != torch.uint8 or resize:
            # copy: the batch may be an inference tensor from the sampler thread, in-place would raise
            x = x.to(torch.float32, copy=True)
            if frames.dtype == torch.uint8:
                x.div_(255)
            if resize:
                x = torch.nn.functional.interpolate(x, size=(th, tw), mode="bilinear", antialias=True, align_corners=False)
            x = x.clamp_(0, 1).mul_(255).to(torch.uint8)
        u8 = x.permute(0, 2, 3, 1).contiguous().numpy()
        out.extend(u8[j] for j in range(u8.shape[0]))
    return out


def _tiny_vae_decode_frames(decoder, x0, max_frames=None, compile_preview=False):
    # Raises on failure so the caller can disable the decoder instead of retrying every step.
    if x0.ndim not in (4, 5):
        return None, None
    span = None
    if x0.ndim == 4:
        frames = decoder.decode(x0[:1])
    else:
        indices = list(range(x0.shape[2]))
        if max_frames is not None and 0 < max_frames < len(indices):
            picks = np.linspace(0, len(indices) - 1, max_frames).round().astype(int).tolist()
            indices = [indices[i] for i in picks]
        frames = decoder.decode_video(x0[:1], frame_indices=indices)
        # the temporal decoder chains memblock state, so a partial request decodes the prefix instead
        prefix = getattr(decoder, "decodes_prefix", False) and len(indices) < x0.shape[2]
        span = (0, len(indices) - 1) if prefix else (indices[0], indices[-1])
    frames = None if frames is None or frames.shape[0] == 0 else frames.cpu()
    return frames, span


def _materialize_frames(frames, max_res=0):
    # a tensor batch comes from the tiny VAE and is converted here on the encoder thread into
    # [H, W, 3] uint8 arrays; the other previewers already hand over PIL
    if isinstance(frames, torch.Tensor):
        return _frames_to_arrays(frames, max_res)
    return list(frames)


def _as_pil(frame):
    return frame if isinstance(frame, Image.Image) else Image.fromarray(frame)


def _normalize_packed_x0(x0, latent_shapes, num_keyframes):
    # Restore standard video latents from flattened packs
    if latent_shapes and len(latent_shapes) > 0:
        target = latent_shapes[0]
        if x0.ndim == 3 and len(target) >= 3:
            cut = 1
            for d in target[1:]:
                cut *= int(d)
            x0 = x0[:, :, :cut].reshape([x0.shape[0]] + list(target)[1:])
    if num_keyframes > 0 and x0.ndim == 5:
        x0 = x0[:, :, :-num_keyframes]
    return x0


def preview_count(source_frames, fps):
    return max(1, (source_frames*fps + 12)//24)


def sample_times(source_frames, tokens, fps):
    # H3 token endpoints follow 0,4,8,12,16,17,... in source frame units.
    positions = np.cumsum(np.resize([1,4,4,4,4],tokens))-1
    count = preview_count(source_frames, fps)
    times = np.minimum(np.arange(count)*source_frames/count, source_frames-1)
    return np.interp(times, positions, np.arange(tokens))


@torch.inference_mode()
def timed_frames(x, source_frames, fps, decoder, fmt, limit, compile_preview=False, on_first=None, indices=None, cancelled=None):
    if x.device.type != "cpu":
        raise ValueError("Preview requires CPU samples")
    positions = sample_times(source_frames, x.shape[2], fps)
    if indices is not None:
        positions = positions[indices]
    result = []
    with torch.device('cpu'):
        start = 0
        while start < len(positions):
            if cancelled and cancelled():
                return None
            size = 1 if start == 0 and on_first else 8
            pos = positions[start:start+size]
            start += size
            lo = torch.as_tensor(pos.astype(np.int64),device=x.device)
            hi = (lo+1).clamp_max(x.shape[2]-1)
            mix = torch.as_tensor(pos%1,device=x.device,dtype=x.dtype).view(1,1,-1,1,1)
            samples = torch.lerp(x.index_select(2,lo),x.index_select(2,hi),mix)
            if decoder is None:
                result.extend(_decode_video_frames_l2rgb(samples,fmt,0))
            else:
                block,_ = _tiny_vae_decode_frames(decoder,samples,compile_preview=compile_preview)
                result.extend(_frames_to_arrays(block,limit))
            if start == 1 and on_first and result:
                on_first(result[0])
    return result



# Cache only paths and settings, never a decoder or GPU tensor.
_cache = OrderedDict()
_rates = {}
_cache_lock = threading.Lock()
_process_lock = threading.Lock()
_disk_budget = 512 * 1024**2


@torch.inference_mode()
def _cuda_frames(entry, fps, x, device, poster, indices=None, cancelled=None):
    from safetensors.torch import load_file
    from .tiny_vae import TinyVAEDecoder

    def first(frame):
        data, _, _ = _encode_animated_webp([frame], fps, entry["quality"], entry["limit"])
        if data:
            poster(data)

    # A private pool releases its own blocks without flushing sampler allocations.
    private = (hasattr(torch.cuda, "use_mem_pool") and
               torch.cuda.get_allocator_backend() == "native")
    # The snapshot is already on the CPU. This stream shares no tensors with
    # the sampler, so frame readback need not wait for its queued kernels.
    stream = torch.cuda.Stream(device=device, priority=-1)
    with torch.cuda.device(device), torch.cuda.stream(stream), (
        torch.cuda.use_mem_pool(torch.cuda.MemPool()) if private else nullcontext()
    ):
        decoder = TinyVAEDecoder(load_file(entry["weights"], device="cpu"),
                                 device=device, dtype=torch.float16)
        try:
            # Interpolate on CPU. TinyVAE transfers only one frame at a time.
            return timed_frames(x, entry["source_frames"], fps, decoder, None,
                                entry["limit"], on_first=first if poster else None,
                                indices=indices, cancelled=cancelled)
        finally:
            del decoder


def _preview_indices(count, tokens, budget):
    # Place the first pass on the target timeline so every decoded frame is reused.
    n = min(count, tokens, max(1, budget))
    return np.arange(n) * count // n


def _cuda_preview(entry, fps, previous, poster, device, draft=None, cancelled=None):
    x = torch.load(entry["path"], map_location="cpu", weights_only=True).float()
    delta = None
    if previous and previous.exists():
        old = torch.load(previous, map_location="cpu", weights_only=True).float()
        delta = (old.mul_(entry["scale"]).sub_(x).norm() / x.numel()**0.5).item()
        del old
    count = preview_count(entry["source_frames"], fps)
    picks = _preview_indices(count, x.shape[2], entry.get("budget", 12))
    if not entry.get("refine", True):
        frames = _cuda_frames(entry, fps, x, device, poster, picks)
    elif draft and len(picks) < count:
        fast = _cuda_frames(entry, fps, x, device, poster, picks)
        info = _write_preview(entry, fps, fast, delta)
        draft(info)
        if cancelled():
            return None
        missing = np.setdiff1d(np.arange(count), picks)
        extra = _cuda_frames(entry, fps, x, device, None, missing, cancelled)
        if extra is None or cancelled():
            return None
        frames = [None] * count
        for indices, images in ((picks, fast), (missing, extra)):
            for idx, image in zip(indices, images):
                frames[idx] = image
    else:
        frames = _cuda_frames(entry, fps, x, device, poster)
    del x
    return _write_preview(entry, fps, frames, delta)


def _write_preview(entry, fps, frames, delta):
    encoded, w, h = _encode_animated_webp(frames, fps, entry["quality"], entry["limit"],
                                           round(entry["source_frames"] * 1000 / 24))
    if not encoded:
        raise RuntimeError("Empty CUDA preview")
    stage = entry["output"].with_suffix(".partial")
    stage.write_bytes(base64.b64decode(encoded))
    stage.replace(entry["output"])
    return dict(w=w, h=h, delta=delta, cuda_initialized=True)


def _decode_file(entry, fps, previous=None, poster=None, draft=None, cancelled=None):
    with _process_lock:
        if not entry["path"].exists():
            return None
        device = comfy.model_management.get_torch_device()
        if entry["weights"] and device.type == "cuda" and torch.version.cuda:
            try:
                return _cuda_preview(entry, fps, previous, poster, device, draft, cancelled)
            except Exception:
                if cancelled and cancelled():
                    return None
                logging.exception("CUDA preview failed, retrying on CPU")
        args = {**entry, "fps": fps, "previous": previous, "poster": bool(poster)}
        script = Path(__file__).with_name("preview_cpu.py")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
                   ROCR_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        command = [sys.executable, "-s", str(script), str(Path(folder_paths.__file__).parent)]
        with subprocess.Popen(command, env=env, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              errors="replace") as child:
            child.stdin.write(json.dumps(args, default=str))
            child.stdin.close()
            log = ""
            result = None
            for line in child.stdout:
                if line.startswith("REDS_FRAME ") and poster:
                    poster(line.split()[1])
                elif line.startswith("REDS_RESULT "):
                    result = json.loads(line.split(" ",1)[1])
                else:
                    log = (log + line)[-2000:]
            if child.wait() or result is None:
                raise RuntimeError(log)
            return result


def rebuild_step(run, step, fps):
    with _cache_lock:
        entry = _cache.get((run,step))
        if entry is None:
            return None
        _rates[run] = fps
    if _decode_file(entry, fps) is None:
        return None
    return entry["output"].read_bytes()


def _remember(run, step, entry):
    with _cache_lock:
        _cache[run,step] = entry
        while len(_cache)>1 and sum(e["size"] for e in _cache.values()) > _disk_budget:
            (old_run,_), old = _cache.popitem(last=False)
            try:
                old["path"].unlink(missing_ok=True)
            except OSError:
                logging.warning("Cannot remove old preview snapshot")
            if not any(k[0]==old_run for k in _cache):
                _rates.pop(old_run,None)


def _snapshot(x, shapes, path):
    # The flat AV pack is sliced as a view. Copy only video to ordinary CPU memory.
    if x.is_nested:
        video = x.unbind()[0]
    elif x.ndim == 3 and shapes:
        shape = tuple(shapes[0])
        video = x[:, :, :int(np.prod(shape[1:]))]
        video = video.detach().to("cpu",copy=True).reshape(shape)
    else:
        video = x
    if video.device.type != "cpu" or x.is_nested or video is x:
        video = video.detach().to("cpu",copy=True)
    torch.save(video.contiguous(), path)


class _PreviewOverrideWrapper:
    def __init__(self, max_resolution, node_id, jpeg_quality, suppress_default, preview_frames=1,
                 preview_fps=12, tiny_vae="none", source_frames=None, refine=True, window=None):
        self.window = window
        self.node_id = str(node_id)
        self.fps = preview_fps
        self.settings = dict(budget=preview_frames, refine=refine, limit=max_resolution, quality=jpeg_quality, source_frames=source_frames,
                             weights=folder_paths.get_full_path("vae_approx",tiny_vae)
                             if tiny_vae != "none" else None)

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback,
                 disable_pbar, seed, latent_shapes):
        run = uuid.uuid4().hex
        out = Path(folder_paths.get_output_directory()) / "reds_outpaint" / "previews" / run
        server = PromptServer.instance
        client = server.client_id
        def send(**payload):
            server.send_sync("reds_h3_override",dict(node_id=self.node_id,run=run,**payload),client)
        levels = sigmas.detach().cpu().tolist()
        if self.window:
            count, warm = self.window
            levels = levels[:warm] * count + levels[warm:]
        send(step=0,total=len(levels)-1,sigmas=levels,window=self.window)
        temp = Path(folder_paths.get_temp_directory()) / "reds_h3_latents"
        out.mkdir(parents=True,exist_ok=True)
        temp.mkdir(parents=True,exist_ok=True)
        previous = temp / (run+"-0.pt")
        _snapshot(noise,latent_shapes,previous)
        started = time.perf_counter()
        timings = []
        latest = 0

        def encode(entry, prev, step, total, elapsed, avg):
            try:
                fps = _rates.get(run,self.fps)
                def poster(image):
                    send(step=step,total=total,poster=image)
                published = False

                def cancelled():
                    return latest > step or _rates.get(run, self.fps) != fps

                def publish(info):
                    nonlocal published
                    if not published:
                        _remember(run,step,entry)
                    send(step=step,total=total,step_ms=elapsed,avg_step_ms=avg,
                         sigma=levels[step-1],sigmas=None,fps=fps,mime="image/webp",
                         refinement=published, source_frames=self.settings["source_frames"],
                         image=base64.b64encode(entry["output"].read_bytes()).decode("ascii"),**info)
                    published = True

                info = _decode_file(entry, fps, prev, poster if step == 1 else None,
                                    publish, cancelled)
                if info and (not published or not cancelled()):
                    publish(info)
            except Exception:
                logging.exception("H3 preview failed")
            finally:
                if step==1:
                    prev.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=1,thread_name_prefix="reds-preview") as pool:
            def on_step(step,x0,x,total):
                nonlocal started,previous,latest
                now = time.perf_counter()
                elapsed = (now-started)*1000
                started = now
                timings.append(elapsed)
                try:
                    index = step+1
                    latest = index
                    path = temp / f"{run}-{index}.pt"
                    _snapshot(x0,latent_shapes,path)
                    entry = dict(self.settings,path=path,size=path.stat().st_size,
                                 output=out/f"step_{index:04d}.webp",scale=levels[0] if step==0 else 1)
                    pool.submit(encode,entry,previous,index,total,elapsed,
                                sum(timings[-8:])/len(timings[-8:]))
                    previous = path
                except Exception:
                    logging.exception("Cannot capture H3 preview")
                if callback:
                    callback(step,x0,x,total)
            return executor(noise,latent_image,sampler,sigmas,denoise_mask,on_step,
                            disable_pbar,seed,latent_shapes=latent_shapes)
