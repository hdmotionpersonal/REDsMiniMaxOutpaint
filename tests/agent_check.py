"""CPU-only contract test. No server, diffusion, weight loading or queue."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch, AsyncMock

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(root / "skills/minimax-video-outpaint/scripts")]
sys.argv[:] = ["test", "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import cv2
import numpy as np
import nodes
import execution
from comfy_extras.nodes_video import SaveVideo
import outpaint

spec = importlib.util.spec_from_file_location("reds", root / "__init__.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["reds"] = mod
spec.loader.exec_module(mod)
from reds import agent
nodes.NODE_CLASS_MAPPINGS.update(mod.NODE_CLASS_MAPPINGS, SaveVideo=SaveVideo)
assert agent.AGENT == outpaint.NODE
assert (mod.NAME in mod.NODE_CLASS_MAPPINGS) == (not mod.AGENT_ONLY)
assert hasattr(mod, "WEB_DIRECTORY") == (not mod.AGENT_ONLY)
assert agent.layout(736,736,"16:9") == ([1312,736],dict(left=288,right=288,top=0,bottom=0))
assert agent.layout(640,1120,"0,640,0,0")[0] == [1280,1120]
assert agent.layout(640,640,"9:16")[0] == [640,1152]
assert agent.layout(641,639,"672x640")[0] == [672,640]
for bad in ("0:1","1:1","640x633","0,0,-1,0","9000,0,0,0"):
    try:
        agent.layout(640,640,bad)
    except ValueError:
        continue
    raise AssertionError(bad)

args = ["clip.mp4","16:9"]
with patch.object(outpaint, "request") as mock:
    body = outpaint.main(args)
    mock.assert_not_called()
    example = root / "skills/minimax-video-outpaint/references/request.json"
    assert body == json.loads(example.read_text())
    ref = outpaint.main(args+["--ref","test.png","--set","turbo=false","--set","steps=7"])
    assert ref["prompt"]["1"]["inputs"]["ref_image_1"] == ["3",0]
    assert json.loads(ref["prompt"]["1"]["inputs"]["options"]) == {"steps":7,"turbo":False}
    mock.return_value = {"canvas":[1312,736]}
    assert outpaint.main(args+["--check"]) == mock.return_value
    mock.assert_called_once()
    mock.reset_mock()
    outpaint.main(args+["--submit"])
    assert [c.args[0].split("/")[-1] for c in mock.call_args_list] == ["plan","prompt"]
    mock.return_value = {"abc":{"status":{"status_str":"success"},
                               "outputs":{"2":{"images":[{"filename":"clip.mp4"}]}}}}
    assert outpaint.main(["--status","abc"])["files"][0]["filename"] == "clip.mp4"

with tempfile.TemporaryDirectory() as tmp, patch.object(mod.folder_paths,"get_input_directory",return_value=tmp):
    clip = cv2.VideoWriter(str(Path(tmp)/args[0]), cv2.VideoWriter_fourcc(*"mp4v"),24,(96,96))
    for _ in range(5):
        clip.write(np.zeros((96,96,3),np.uint8))
    clip.release()
    graph = mod.mark_decode_requests(body)["prompt"]
    assert graph["1"]["inputs"]["decode_requested"]
    result = asyncio.run(execution.validate_prompt("agent-test",graph,None))
    assert result[0], result
    schema = mod.RedsOutpaint._schema(compact=True)
    for key in agent.FILES:
        file = mod.CATALOG[key][2]
        schema["required"][key] = ([file,"None"], {"default":file})
    with patch.object(mod.RedsOutpaint,"_schema",return_value=schema):
        p, info = agent.prepare(*args)
        assert info["canvas"] == [160,96] and not p["live_preview"] and p["headless"]
        assert info["steps"] == 12 and p["prompt"]
        req = AsyncMock()
        req.json.return_value = {"source_file":args[0], "canvas":args[1]}
        response = asyncio.run(agent.plan(req))
        assert response.status == 200 and json.loads(response.body) == info
        req.json.return_value["canvas"] = "wrong"
        assert asyncio.run(agent.plan(req)).status == 400
        assert agent.AgentOutpaint.IS_CHANGED(args[0]) == (Path(tmp)/args[0]).stat().st_mtime_ns
        assert agent.prepare(*args,options='{"fuse_method":"relative"}')[0]["fuse_method"] == "relative"
        graph["2"]["inputs"]["video"] = ["1",4]
        assert not mod.mark_decode_requests(body)["prompt"]["1"]["inputs"]["decode_requested"]
        for options in ('{"seed":1}','{"steps":0}','{"turbo":1}','{"live_preview":true}','{"model":"fake"}'):
            try:
                agent.prepare(*args,options=options)
            except ValueError:
                continue
            raise AssertionError(options)
        with patch.object(mod.RedsOutpaint,"run") as run:
            agent.AgentOutpaint().run(*args,options='{"turbo":false,"steps":7}',ref_image_1="ref")
            params = run.call_args.kwargs
            assert params["normal_steps"] == 7 and params["ref_image_1"] == "ref"
        schema["required"]["model"] = (["other"],{"default":"other"})
        try:
            agent.prepare(*args)
        except ValueError as exc:
            assert "Missing models" in str(exc)
        else:
            raise AssertionError("unexpected fallback")
print("PASS agent geometry, metadata, options, model selection, client and ComfyUI prompt validation")
