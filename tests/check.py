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
    batch = mod.frames(name)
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
