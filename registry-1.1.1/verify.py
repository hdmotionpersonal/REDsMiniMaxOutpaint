"""Run with the ComfyUI interpreter and ComfyUI path. No queue and no weights."""
import sys, pathlib, json, tempfile, asyncio, importlib.util
from unittest.mock import patch
root=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(pathlib.Path(sys.argv[1]).resolve()))
sys.argv[:]=["verify","--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import nodes, folder_paths, execution, cv2, numpy as np
from comfy_extras.nodes_video import LoadVideo,SaveVideo
from comfy_api.latest import InputImpl
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    nodes.NODE_CLASS_MAPPINGS.update(mod.NODE_CLASS_MAPPINGS)
    return mod
pack=load("reds",pathlib.Path(sys.path[0])/"custom_nodes"/"redsminimaxoutpaint"/"__init__.py")
assert "MiniMaxH3VideoOutpaint" in pack.NODE_CLASS_MAPPINGS
bridge=load("bridge",root/"frame_pilot.py")
for item in json.loads((root/"weights.json").read_text()):
    group, repo, name, size, sha = pack.CATALOG[item["key"]]
    assert item["path"] == group+"/"+name and item["bytes"]==size and item["sha256"]==sha
    assert item["url"]=="https://huggingface.co/"+repo+"/"+name
nodes.NODE_CLASS_MAPPINGS.update(LoadVideo=LoadVideo,SaveVideo=SaveVideo)
with tempfile.TemporaryDirectory() as d, patch.object(folder_paths,"get_input_directory",return_value=d):
    fn=str(pathlib.Path(d)/"clip.mp4")
    f=cv2.VideoWriter(fn,cv2.VideoWriter_fourcc(*"mp4v"),24,(320,256))
    arr=np.zeros((256,320,3),np.uint8)
    for _ in range(22):f.write(arr)
    f.release()
    cv2.imwrite(str(pathlib.Path(d)/"guide.png"),arr)
    for path in [root]:
        for p in path.glob("*.api.json"):
            graph=json.loads(p.read_text())
            result=asyncio.run(execution.validate_prompt("test",pack.mark_decode_requests(graph)["prompt"],None))
            assert result[0],result
            print("GRAPH",path.name,p.name,"OK")
    for p in root.glob("*.workflow.json"):
        g=json.loads(p.read_text())
        ids={n["id"]:n for n in g["nodes"]}
        for idx,src,slot,dst,port,t in g["links"]:
            assert idx in ids[src]["outputs"][slot]["links"] and ids[dst]["inputs"][port]["link"]==idx
            assert ids[src]["outputs"][slot]["type"]==t==ids[dst]["inputs"][port]["type"]
    v=InputImpl.VideoFromFile(fn)
    with patch.object(pack.AgentOutpaint,"run",return_value=("movie",)) as call:
        for ratio in bridge.RATIOS:
            assert bridge.RedsFramePilot().render(v,ratio)==("movie",)
            args=call.call_args.kwargs
            assert args["decode_requested"]
            expected=pack.agent.layout(320,256,ratio)[0]
            assert args["canvas"]=="x".join(map(str,expected))
        try: bridge.RedsFramePilot().render(v,"20:1")
        except ValueError: pass
        else: raise AssertionError()
    print("PASS real video metadata, preset geometry, links, invalid aspect and mocked sampler")
