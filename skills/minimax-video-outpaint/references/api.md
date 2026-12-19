# MiniMax H3 video outpainting for ComfyUI agents

Use `MiniMaxH3VideoOutpaint` to uncrop a shot, extend borders or reframe video with generative fill. The node shares the editor's H3 pipeline. A request needs only a source and a canvas. There is no provider account, browser session, live preview, editor state or client-side model inventory. Running H3 still requires the weights and adequate GPU and host memory.

## Install once

An existing installation of [Red'sMiniMaxOutpaint](https://github.com/hdmotionpersonal/RedsMiniMaxOutpaint) with the agent node needs no extra plug-in. For a new dedicated worker, run from ComfyUI.

~~~sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/hdmotionpersonal/RedsMiniMaxOutpaint.git custom_nodes/RedsMiniMaxOutpaint
git -C custom_nodes/RedsMiniMaxOutpaint sparse-checkout set h3_runtime skills/minimax-video-outpaint
~~~

Set the environment variable `REDS_OUTPAINT_AGENT_ONLY=1` in the ComfyUI **server** environment before startup for this sparse installation. It skips the extension's editor, thumbnail, preview and download routes. It also hides the original node, so use a full installation with the variable unset on shared desktop systems. For an existing sparse installation, run `git sparse-checkout disable` inside the repository to restore all files before enabling the editor.

Use a ComfyUI build with MiniMax H3, SaveVideo and the native context window implementation. Provision the [documented weights](https://github.com/hdmotionpersonal/RedsMiniMaxOutpaint#models-and-sampling) on the server. TAEH3 is unnecessary. The Turbo LoRA is needed only with Turbo enabled. KJNodes is optional. Restart after installation. Confirm availability with `GET /object_info/MiniMaxH3VideoOutpaint`.

Copy this skill folder into the client's skill directory or let an agent read [SKILL.md](../SKILL.md). Clients without skill support can use HTTP directly. The Python client makes no uploads, installs or downloads.

## Plan and submit

Place the clip in the authorized server's ComfyUI input directory. File paths are relative to that directory. Use a trusted ComfyUI endpoint. Examples assume the client is running from the skill folder.

~~~sh
python scripts/outpaint.py clip.mp4 16:9 --check
python scripts/outpaint.py clip.mp4 16:9 --seed 42 --set turbo=false --set steps=30
python scripts/outpaint.py clip.mp4 0,640,0,0 --ref scene.png --prompt "Extend <Video 1> to the right using the architecture in <Picture 1>."
~~~

The last two commands only emit JSON. Add `--check` to inspect the plan, then `--submit` to that same command for an authorized render. Requests use standard ComfyUI server paths. Use `--server URL` for a different base URL.

1. Send the scalar inputs below to `POST /reds_outpaint/plan` with JSON content type. Exclude graph connections. HTTP 200 returns source and output dimensions, margins, fps, seed, Turbo, steps and sliding window state. HTTP 400 returns an error. This reads metadata and checks model selection and option types. It does not verify model integrity, references, full decoding, token fit or available memory.
2. Submit the [example request](request.json) to `POST /prompt` once, replacing the inputs with the checked values. Keep the returned `prompt_id`.
3. Read `GET /history/{prompt_id}` or use `python scripts/outpaint.py --status PROMPT_ID`. The example saves to the server's output directory under `video/`. Use the returned filename and subfolder. An empty history entry can mean pending, unknown or expired. Check `GET /queue` before retrying. A POST timeout can occur after acceptance.

~~~json
{"source_file":"clip.mp4","canvas":"16:9"}
~~~

## Input contract

| Input | Meaning |
| --- | --- |
| source_file | Required 24 fps MP4, MOV, MKV, WebM, AVI or M4V. Use a relative path under input. |
| canvas | Required string. A ratio such as 16:9 centers and expands the shot on a 32 px grid. A size such as 1312x736 centers it exactly. A string such as 0,640,0,0 specifies left, right, top and bottom in pixels. |
| prompt | Optional replacement for the built-in continuation prompt. Empty uses the default. |
| seed | Unsigned 64-bit integer, default 2. Keep within the safe integer range for JavaScript clients. |
| options | Optional JSON **string**. Use the table below or repeat --set key=value in the client. |
| ref_image_1 through ref_image_3 | Optional IMAGE links from LoadImage. Each uses the first image. Number pictures in connected order, skipping gaps. |

The source stays at its original size. The output must grow by at least one pixel, fit the entire source, have both dimensions divisible by 32 and use at most 8192 pixels per side. Ratios are approximate. A 736x736 source at 16:9 yields 1312x736. For strict framing, request exact dimensions or margins.

~~~json
{"source_file":"clip.mp4","canvas":"16:9","seed":42,"options":"{\"turbo\":false,\"steps\":30}"}
~~~

| Option | Behavior |
| --- | --- |
| turbo, steps | Turbo defaults to true with 12 steps. Normal uses 30. An explicit count overrides the active mode only. |
| feather_px, feather_strength | Default 32 pixels at 100 percent. Controls blending inside the original edge. |
| model, text_encoder, video_vae, lora, turbo_lora | Use installed ComfyUI filenames including subfolders. Missing default files fail before sampling. Set lora to the string None to disable the base LoRA. |
| lora_strength, turbo_strength | Default 1. Active Turbo requires a nonzero strength. |
| sampler, scheduler, denoise | Defaults are euler_ancestral, simple and 1. |
| token_budget | Default 85000. Adjusts the conditioning video within the backend ceiling. It cannot shrink the output latent. |
| sliding_window, window_frames, window_overlap | Defaults are false, 124 and 39. For longer shots enable native windows. The runtime may shorten them to fit the budget. |
| sequential_steps, carry_frames, fuse_method | Defaults are 4, 22 and pyramid. Other methods are relative, flat and overlap-linear. |
| low_vram_attention, chunk_feed_forward | Enabled when the corresponding KJNodes are available. |
| head_chunks, ffn_chunks, seq_threshold | Defaults are 8, 8 and 4096. |

## Outputs and cost

Connect a consumer. Outputs in order are 0 VIDEO, 1 AUDIO, 2 FLOAT fps, 3 IMAGE frames and 4 LATENT video. The supplied graph connects VIDEO to SaveVideo. For a latent pipeline replace SaveVideo with a compatible consumer connected to output 4 and an output node. Without VIDEO or IMAGE connections the final VAE decode is skipped. Decoded outputs trim H3 end padding. For external decoding trim to the original frame count. Audio follows the input, with silence for missing audio.

The agent always disables live preview. A preflight never samples. For long shots, use sliding windows when authorized. If the minimum reference still exceeds the limit, report the constraint before changing resolution or duration.
