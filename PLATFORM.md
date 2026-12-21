# Hosted MiniMax H3 pilot

Install this branch as a single ComfyUI package in an isolated review environment. It includes MiniMaxH3VideoOutpaint and the file-backed VIDEO adapter RedsFramePilot. Avoid installing another copy alongside it. See README.md for dependencies and model files. Provision weights on the server before testing.

Import Extend.workflow.json or Directed.workflow.json. Select a local 24 fps file in LoadVideo (5–120 frames, up to 100 MiB). Try a 512 × 512 clip and a 16:9 canvas. Directed also accepts one reference image. SaveVideo receives the generated VIDEO. Output is rounded to the 32-pixel grid and capped at 1.1 MP and 1536 pixels per edge. Enforce upload, decode, memory and execution limits at the platform level.

Review only. Hosted inference has not been validated. Confirm regional controls and downstream terms under the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) before enabling access. No weights are included.
