"""Run with ComfyUI Python: python tests/check.py PATH_TO_COMFYUI"""
import sys
import tempfile
import importlib.util
from pathlib import Path
import cv2
import numpy as np

base = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(base), str(base / "custom_nodes/comfyui-minimax-h3-audio-T8")]
sys.argv[:] = [sys.argv[0], "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import torch
import nodes
import folder_paths
from h3_t8.nodes_reframe import MiniMaxH3ReFramePlateT8
from h3_t8.reframe import cell_noise_mask

spec = importlib.util.spec_from_file_location("reds", Path(__file__).resolve().parents[1] / "__init__.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
node = mod.RedsOutpaint()
schema = node.INPUT_TYPES()
print({k:v[1]["default"] for k,v in schema["required"].items() if k in
       ("model","lora","turbo_lora","text_encoder","video_vae","audio_vae")})
rgb = torch.rand(5,64,96,3)
assert set(schema["optional"]) == {"custom_sampler", "custom_sigmas"}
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
    plate = MiniMaxH3ReFramePlateT8.execute(a,b,24,c,d)[0]
    assert cell_noise_mask(plate).shape[-2:]==(6,8)
print("PASS preview / video / seek / T8 masks")
from comfy.nested_tensor import NestedTensor
from types import SimpleNamespace
import base64
settings = {k:v[1]["default"] for k,v in schema["required"].items() if len(v)>1}
settings.update(preview_frames=3, preview_every=2, preview_decoder="Latent RGB")
video = torch.rand(1,24,5,4,6)
av = NestedTensor((video,torch.rand(1,32,2,12)))
original = video.clone()
preview_dir = tempfile.TemporaryDirectory()
folder_paths.set_output_directory(preview_dir.name)
messages = []
mod.server = SimpleNamespace(client_id="test",send_sync=lambda event,data,sid:messages.append(data))
def sample(noise,samples,sampler,sigmas,**kwargs):
    for i in range(4):
        kwargs["callback"](i,samples,samples,4)
    return samples
for mode in ["Latent RGB","TAEH3"]:
    if mode == "TAEH3" and not folder_paths.get_full_path("vae_approx","taeh3.safetensors"):
        continue
    settings["preview_decoder"]=mode
    messages.clear()
    result = mod.sample_live(SimpleNamespace(sample=sample,model_patcher=SimpleNamespace(load_device="cpu")),
        SimpleNamespace(seed=2,generate_noise=lambda _:None),None,range(5),{"samples":av},"9",settings)
    assert [m["step"] for m in messages]==[1,2,3,4]
    assert all(m["decoder"]==mode and base64.b64decode(m["webp"])[8:12]==b"WEBP" for m in messages)
    files = sorted((Path(preview_dir.name)/"reds_outpaint"/"previews"/messages[0]["run"]).glob("*.webp"))
    assert len(files)==4
    with mod.Image.open(files[-1]) as clip:
        assert clip.n_frames==3
    assert torch.equal(original,video)
    print("PASS",mode)
calls=[]
mod.call=lambda *args: calls.append(args) or (args[1],)
for a,b in [(False,False),(True,False),(False,True),(True,True)]:
    calls.clear()
    mod.optimize(None,dict(settings,low_vram_attention=a,chunk_feed_forward=b))
    assert len(calls)==int(a)+int(b)
print("PASS optimization switches")

assert node.RETURN_TYPES == ("LATENT","AUDIO","FLOAT")
split, audio_out, rate = mod.outputs({"samples":av,"noise_mask":av},silent,fps)
assert split["samples"] is video and split["noise_mask"] is video
assert audio_out is silent and rate == 24.0 and type(rate) is float
print("PASS video_latent / audio / fps")
