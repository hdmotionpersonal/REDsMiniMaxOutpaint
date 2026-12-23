"""Run with ComfyUI Python: python tests/check.py PATH_TO_COMFYUI"""
import sys
import tempfile
import importlib.util
from pathlib import Path
import cv2
import numpy as np

base = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(base))
sys.argv[:] = [sys.argv[0], "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import torch
import nodes
import folder_paths


spec = importlib.util.spec_from_file_location("reds", Path(__file__).resolve().parents[1] / "__init__.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["reds"] = mod
spec.loader.exec_module(mod)
from reds.h3_runtime.reframe import cell_noise_mask
node = mod.RedsOutpaint()
schema = node.INPUT_TYPES()
assert schema["optional"]["external_model"][0] == "MODEL"
from unittest.mock import Mock, patch
external = Mock()
params = dict(external_model=external, lora="None", turbo=False, normal_steps=4,
              custom_sampler=object(), custom_sigmas=object(), low_vram_attention=True,
              chunk_feed_forward=False)
with patch.object(nodes, "UNETLoader") as loader:
    with patch.object(mod, "call", return_value=("patched",)) as apply_patch:
        params["head_chunks"] = 8
        assert node._pipeline(params)[0] == "patched"
        apply_patch.assert_called_once_with("MiniMaxLowVRAMAttention", external.clone.return_value, 8)
    params["low_vram_attention"] = False
    assert node._pipeline(params)[0] is external.clone.return_value
    loader.assert_not_called()
    params.update(external_model=None, model="local", low_vram_attention=False)
    node._pipeline(params)
    loader.return_value.load_unet.assert_called_once_with("local", "default")
assert all("reference_width" not in schema[group] for group in ("required","optional"))
for spec in [*schema["required"].values(), *schema["optional"].values()]:
    assert spec[1]["tooltip"]
assert schema["optional"]["token_budget"][1]["default"] == 85000
from reds.h3_runtime.budget import has_int64_offsets
kernels = [f"def quant_{name}_per_thread_int8_kernel():\n" +
           "".join(f"    {x} = tl.program_id(0).to(tl.int64)\n" for x in ("off_blk", "off_h", "off_b"))
           for name in ("query","key")]
assert has_int64_offsets("".join(kernels))
assert not has_int64_offsets(kernels[0])
assert not has_int64_offsets("".join(kernels).replace(".to(tl.int64)", "", 1))
print("PASS tooltips and SageAttention fix detection")
print({k:v[1]["default"] for k,v in schema["required"].items() if k in
       ("model","lora","turbo_lora","text_encoder","video_vae","audio_vae")})
rgb = torch.rand(5,64,96,3)
for i in range(1,4):
    assert schema["optional"][f"ref_image_{i}"][0] == "IMAGE"
assert {"custom_sampler","custom_sigmas"} <= schema["optional"].keys()
with tempfile.TemporaryDirectory() as tmp:
    folder_paths.set_input_directory(tmp)
    name = "sample clip.mp4"
    writer = cv2.VideoWriter(str(Path(tmp)/name),cv2.VideoWriter_fourcc(*"mp4v"),24,(96,64))
    for i in range(5):
        writer.write(np.full((64,96,3),i*50,dtype=np.uint8))
    writer.release()
    batch, silent, fps = mod.frames(name)
    assert fps == 24.0 and silent["waveform"].shape == (1,2,10000)
    assert not silent["waveform"].any()
    import subprocess, shutil
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg","-loglevel","error","-i",str(Path(tmp)/name),"-f","lavfi",
            "-i","sine=frequency=440:sample_rate=44100:duration=0.21","-c:v","copy","-c:a","pcm_s16le",
            str(Path(tmp)/"tone.mov")],check=True)
        _, sound, fps = mod.frames("tone.mov")
        assert sound["sample_rate"] == 44100 and sound["waveform"].abs().max() > 0.01
        print("PASS source audio 44100 Hz and FPS",fps)
    assert batch.shape == rgb.shape
    for i in (0,2,4):
        data, headers = mod.thumbnail(name,i)
        assert headers["X-Frames"]=="5" and headers["X-Width"]=="96"
        image = cv2.imdecode(np.frombuffer(data,np.uint8),1)
        assert abs(image.mean() - batch[i].mean().item()*255)<5
for f in (0,16,32):
    a,b,c,d = mod.canvas(rgb,32,0,0,32,f)
    assert torch.equal(a[:,:64,32:],rgb)
    assert b.sum()==5*(96*128-64*96)
    assert (c[0,0,32:]>0).sum()==f
    assert (c[0,:64,-1]>0).sum()==f
    assert torch.equal(d,c.eq(0).float())
    plate = mod.prepare_reframe_plate(a,b,24,c,d)
    assert cell_noise_mask(plate).shape[-2:]==(6,8)
print("PASS preview / video / seek / embedded ReFrame masks")
from comfy.nested_tensor import NestedTensor
from types import SimpleNamespace
import base64
settings = {k:v[1]["default"] for k,v in schema["required"].items() if len(v)>1 and "default" in v[1]}
settings.update(preview_frames=3, preview_every=2, preview_decoder="Latent RGB")
video = torch.rand(1,24,5,4,6)
av = NestedTensor((video,torch.rand(1,32,2,12)))
from reds import preview_override as preview
from unittest.mock import patch, Mock
from reds.h3_runtime import conditioning
assert conditioning.fit_reference(864,768,76567,60) == (384,352)
for budget in (80000,85000,90000,99000,120000):
    w,h = conditioning.fit_reference(864,768,76567,60,budget)
    assert 76567 + w*h//1024*60 <= budget
    print("H3",budget,w,h,76567 + w*h//1024*60)
assert conditioning.fit_reference(640,480,1000,60) == (640,480)
assert conditioning.fit_reference(320,320,84940,60) == (32,32)
try:
    conditioning.fit_reference(864,768,84941,60)
except ValueError:
    pass
else:
    raise AssertionError("impossible H3 token budget accepted")
assert schema["optional"]["token_budget"][1]["min"] == 1
from comfy.text_encoders.minimax import process_video_block
for requested, size in [(1,32),(60,32),(240,64),(1000,128),(85000,192),(99000,192)]:
    w,h,limit = conditioning.plan_reference(768,768,96825,52,8,requested,99000)
    assert (w,h) == (size,size)
    patches, grid = process_video_block(torch.zeros(2,h,w,3))
    cost = 52 * (size//32)**2 + 8 * len(patches)//4
    assert cost == conditioning.video_cost(w,h,52,8) <= limit <= 2175
    print("velo",requested,w,h,cost,96825+cost)
assert conditioning.plan_reference(768,384,0,52,8,120,99000) == (32,32,120)
try:
    conditioning.plan_reference(768,768,98917,52,8,1,99000)
except ValueError:
    pass
else:
    raise AssertionError("backend ceiling must hold even at minimum reference size")
print("PASS H3 video reference budget")
for n in range(4):
    pictures = [torch.full((2,128,192,3), (i+1)/4) for i in range(n)]
    prompt = "<Video 1> " + " ".join(f"<Picture {i+1}>" for i in range(n))
    clip, vae = Mock(), Mock()
    clip.tokenize.return_value = {"qwen":[[0]*20]}
    clip.encode_from_tokens_scheduled.return_value = [[torch.zeros(1,20,8),{}]]
    vae.encode.side_effect = lambda x: torch.zeros(1,24,1,x.shape[1]//16,x.shape[2]//16)
    with patch.object(conditioning,"bind_reframe_latent",return_value=None):
        pos,_ = conditioning.condition(plate,clip,vae,prompt,pictures)
    items = clip.tokenize.call_args.kwargs["minimax_ref_items"]
    blocks = pos[0][1]["minimax_refs"]
    assert [v["type"] for v in items] == [v["kind"] for v in blocks] == ["image"]*n+["video"]
    for i,item in enumerate(items[:-1]):
        img = item["data"]
        assert img.shape[0] == 1 and abs(float(img.mean())-(i+1)/4)<0.01
        assert img.shape[1:3] == (blocks[i]["latent_h"]*16,blocks[i]["latent_w"]*16)
print("PASS 0-3 image references with video")

# Verify the two passes partition the requested timeline without a GPU.
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "step.pt"
    torch.save(torch.zeros(1,24,27,1,1), path)
    entry = dict(path=path, source_frames=80, budget=12)
    for interrupt in (False, True):
        decoded, published = [], []
        def decode(*args):
            decoded.extend(args[5])
            return list(args[5])
        def write(entry, fps, frames, delta):
            published.append(frames)
            return {"n":len(frames)}
        with patch.object(preview, "_cuda_frames", decode), patch.object(preview, "_write_preview", write):
            info = preview._cuda_preview(entry,18,None,None,None,lambda _:None,lambda:interrupt)
        assert published[0] == list(range(0,60,5))
        if interrupt:
            assert info is None and len(decoded) == 12
        else:
            assert published[1] == sorted(decoded) == list(range(60))
    for cap, expected in ((1,1),(12,12),(1024,27)):
        decoded, published = [], []
        with patch.object(preview, "_cuda_frames", decode), patch.object(preview, "_write_preview", write):
            result = preview._cuda_preview(dict(entry,refine=False,budget=cap),18,None,None,None)
        assert result["n"] == len(decoded) == expected and len(published) == 1
    assert len(preview._preview_indices(4,27,12)) == 4
print("PASS progressive preview reuse and cancellation")
from PIL import Image
import io
if folder_paths.get_full_path("vae_approx","taeh3.safetensors"):
    decoder = preview.load_tiny_vae_decoder("taeh3.safetensors", device="cpu", dtype=torch.float32)
    assert decoder is not None
    clips = []
    with torch.inference_mode():
        for offset in (0, .5):
            samples = (video+offset,av.unbind()[1])
            packed, shapes = mod.comfy.utils.pack_latents(samples)
            x0 = preview._normalize_packed_x0(packed,shapes,0)
            assert torch.equal(x0,samples[0])
            batch, span = preview._tiny_vae_decode_frames(decoder,x0,3)
            data, width, height = preview._encode_animated_webp(preview._materialize_frames(batch,64),4,85,64)
            with Image.open(io.BytesIO(base64.b64decode(data))) as clip:
                assert clip.n_frames == 3
                clips.append(clip.convert("RGB").tobytes())
    assert clips[0] != clips[1]
    print("PASS TAEH3 step refresh")
calls=[]
mod.call=lambda *args: calls.append(args) or (args[1],)
for a,b in [(False,False),(True,False),(False,True),(True,True)]:
    calls.clear()
    mod.optimize(None,dict(settings,low_vram_attention=a,chunk_feed_forward=b))
    assert len(calls)==int(a)+int(b)
print("PASS optimization switches")

assert node.RETURN_TYPES == ("VIDEO","AUDIO","FLOAT","IMAGE","LATENT")
movie, audio_out, rate, images, split = mod.outputs({"samples":av,"noise_mask":av},silent,fps)
assert split["samples"] is video and split["noise_mask"] is video
assert movie is None and images is None
assert audio_out is silent and rate == 24.0 and type(rate) is float
print("PASS video_latent / audio / fps")

from reds.model_downloads import _trusted_url
for url in ("http://huggingface.co/a", "https://huggingface.co.evil.example/a",
            "https://huggingface.co@localhost/a", "https://127.0.0.1/", "file:///tmp/x"):
    try:
        _trusted_url(url)
    except ValueError:
        continue
    raise AssertionError(url)
assert _trusted_url("https://cas-bridge.xethub.hf.co/x")
print("PASS download redirect restrictions")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "step.pt"
    torch.save(video, path)
    output = path.with_suffix(".webp")
    for weights in (None, folder_paths.get_full_path("vae_approx", "taeh3.safetensors")):
        posters = []
        entry = dict(path=path, output=output, weights=weights, scale=1.0,
                     source_frames=10, quality=85, limit=64, budget=3, refine=False)
        info = preview._decode_file(entry, 12, path, posters.append)
        assert not info["cuda_initialized"] and info["delta"] == 0 and len(posters) == 1
        with Image.open(output) as clip:
            assert clip.n_frames == 3
        assert preview._decode_file(entry, 12, cancelled=lambda: True) is None
print("PASS CPU fallback, cancellation and WebP")
