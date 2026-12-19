---
name: minimax-video-outpaint
description: Extend video beyond the original frame with MiniMax H3 in ComfyUI. Use for video outpainting, generative border fill, uncropping or reframing to widescreen, vertical or square formats while keeping the source in place. Excludes still images, ordinary crops and temporal extension.
---

# Video outpainting

Use an installed MiniMaxH3VideoOutpaint server. The client requires only Python 3.10+ and works from this skill directory. No browser or provider SDK is needed.

1. Use the user's authorized ComfyUI server and a 24 fps clip already under its input directory. Supply relative paths. Never silently retime or replace a clip.
2. Choose a ratio such as 16:9 for centered expansion, an exact aligned size such as 1312x736, or left,right,top,bottom pixels such as 0,640,0,0. Final width and height must be multiples of 32. At least one edge must grow.
3. Check the plan. Verify the returned canvas and margins against the request. The check cannot predict VRAM, token fit or output quality.
4. Submit once only when generation is authorized. Store the prompt_id. Poll status at intervals. If the server times out, check queue and history before retrying. A missing history entry does not establish failure.
5. Report success only after history shows success and a saved file. Give its subfolder and filename. Distinguish a saved file from a visually reviewed result.

~~~sh
python scripts/outpaint.py clip.mp4 16:9 --check
python scripts/outpaint.py clip.mp4 16:9 --submit
python scripts/outpaint.py --status PROMPT_ID
~~~

Without an action flag the script prints a ComfyUI API request offline. The default server is http://127.0.0.1:8188. Pass --server URL on each call for another authorized host.

Omit --prompt for seamless continuation. A custom prompt replaces the default. Refer to <Video 1> and up to three --ref image paths as <Picture 1>, <Picture 2>, <Picture 3> in order. Keep the same arguments for check and submit. Set --seed 42 for comparisons. Use --set sliding_window=true for long shots or --set turbo=false for normal sampling. Never change requested settings to work around a failure without agreement.

For installation, raw HTTP, latent outputs or advanced controls, see the [API guide](references/api.md).
