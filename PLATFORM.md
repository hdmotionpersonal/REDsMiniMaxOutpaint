# Hosted MiniMax H3 pilot

Extract REDsMiniMaxOutpaint-RunningHub-1.1.1.zip directly under ComfyUI/custom_nodes in an isolated review environment. Use the attached ZIP asset for this headless build. It includes MiniMaxH3VideoOutpaint and the file-backed VIDEO adapter RedsFramePilot. Avoid installing another copy alongside it. Use a current ComfyUI build with native MiniMax H3 Ref2VA support and its standard dependencies. The optional CPU verifier needs OpenCV. Provision the five files listed in weights.json under ComfyUI/models using the indicated relative paths. Restart ComfyUI. The archive omits the web editor, live preview and model download routes.

From the extracted package directory, run `python verify_runninghub.py /path/to/ComfyUI` in the ComfyUI environment. This validates registration, workflow links, weight metadata and API graphs on CPU using synthetic inputs and a mocked sampler. No GPU inference or queue submission occurs.

Import Extend.workflow.json or Directed.workflow.json. Select a local 24 fps file in LoadVideo (5–120 frames, up to 100 MiB). Try a 512 × 512 clip and a 16:9 canvas. Directed also accepts one reference image. SaveVideo receives the generated VIDEO. Output is rounded to the 32-pixel grid and capped at 1.1 MP and 1536 pixels per edge. Enforce upload, decode, memory and execution limits at the platform level.

Review only. Hosted inference has not been validated. Confirm regional controls and downstream terms under the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before enabling access. No weights are included.
