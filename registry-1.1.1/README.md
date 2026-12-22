# MiniMax H3 video outpainting for RunningHub and Tensor.Art

Install [redsminimaxoutpaint 1.1.1](https://registry.comfy.org/nodes/redsminimaxoutpaint) with ComfyUI Manager. Restart ComfyUI and check for MiniMaxH3VideoOutpaint. Use one installation only. The workflows in this directory use the published engine. The previous standalone RunningHub archive already bundles an engine and adapter.

## Registry only

Import RegistryExtend.workflow.json for a landscape canvas or RegistryDirected.workflow.json for portrait with one reference. The matching .api.json files contain ComfyUI prompt envelopes. Map the uploaded video to a per-job input path relative to ComfyUI/input and set source_file to that path. The examples use clip.mp4 and guide.png. Start with a 512 × 512, 24 fps clip lasting 2–5 seconds. The VIDEO output connects to SaveVideo.

## When the uploader requires LoadVideo

Copy only frame_pilot.py to ComfyUI/custom_nodes alongside the Registry installation and restart. Extend.workflow.json and Directed.workflow.json use this optional RedsFramePilot adapter. It requires a file-backed VIDEO and delegates inference to MiniMaxH3VideoOutpaint. It enforces additional pilot limits. The Registry-only graphs do not include those limits.

## Review

Provision the five weights listed in weights.json. Isolate each job, validate paths and enforce upload, duration, resolution, memory and runtime limits on the host. Review the [H3 terms](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before launch.

Run python verify.py /path/to/ComfyUI using the ComfyUI interpreter with OpenCV. This checks API validation, graph links, model metadata and adapter geometry with synthetic video and mocked inference. Hosted GPU rendering and approval are pending.
