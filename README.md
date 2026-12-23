<div align="center">

# Red'sMiniMaxOutpaint

**Video outpainting for ComfyUI · MiniMax H3 · v1.1.2**

Extend a shot beyond its original frame. Drag the canvas edges, guide the new scene with text or images, and watch it take shape inside one node.

[**Install**](#installation) · [**Agent API**](#ai-agents) · [**Canvas editor**](#editor) · [**Live preview**](#h3-live) · [**Examples folder**](examples/) · [**Download examples with media**](https://github.com/hdmotionpersonal/REDsMiniMaxOutpaint/archive/refs/heads/codex/example-media.zip)

</div>

<table>
<tr>
<td width="47%" valign="top"><a href="https://raw.githubusercontent.com/hdmotionpersonal/RedsMiniMaxOutpaint/1d5ce1dd218e325662363be548d7f258c4b25a8a/demos/explainer_velo.mp4"><img src="docs/velo.webp" width="100%" alt="A cyclist reframed in portrait, landscape and square formats"></a><br><b>Extend the frame</b><br>Reframe one shot for portrait, widescreen and square delivery.<br><a href="https://raw.githubusercontent.com/hdmotionpersonal/RedsMiniMaxOutpaint/1d5ce1dd218e325662363be548d7f258c4b25a8a/demos/explainer_velo.mp4">Full explainer · 29 s · MP4</a></td>
<td width="53%" valign="top"><a href="https://raw.githubusercontent.com/hdmotionpersonal/RedsMiniMaxOutpaint/1d5ce1dd218e325662363be548d7f258c4b25a8a/demos/explainer_bot.mp4"><img src="docs/bot.webp" width="100%" alt="A robot joins a dancer in the extended frame"></a><br><b>Direct the new space</b><br>Bring a new dance partner into the shot with an image reference.<br><a href="https://raw.githubusercontent.com/hdmotionpersonal/RedsMiniMaxOutpaint/1d5ce1dd218e325662363be548d7f258c4b25a8a/demos/explainer_bot.mp4">Full explainer · 56 s · MP4</a></td>
</tr>
</table>

### One editor, two modes

**Simple** puts framing and the prompt first. **Advanced** reveals the models, sampling controls and memory settings behind the same shot.

<table>
<tr><th width="62%">Simple</th><th width="38%">Advanced</th></tr>
<tr>
<td valign="top"><a href="docs/simple.png"><img src="docs/simple.png" width="100%" alt="Simple mode with the canvas, prompt, Turbo switch and seed"></a><p><b>Frame the shot</b></p>
<ul>
<li>Drag the turquoise handles to extend the shot.</li>
<li>Hold an alignment icon to pick an edge.</li>
<li>Scrub to check the subject at the end of the clip.</li>
<li>Switch to Advanced to inspect the active LoRAs.</li>
</ul>
<p><i>Click either screenshot to open it at full resolution.</i></p></td>
<td valign="top"><a href="docs/advanced.png"><img src="docs/advanced.png" width="100%" alt="Advanced mode showing LoRA, sampling, memory and preview controls"></a></td>
</tr>
</table>

**New in 1.1.2 - external MODEL input.** Connect a MiniMax H3 Ref2VA loader through your own LoRA and attention nodes to `external_model` in Simple or Advanced mode. Only the model selector is disabled while connected. Low VRAM Attention remains optional. Turn it off if your upstream attention patch conflicts with it. Local LoRAs still apply after your chain. If already loaded upstream, set `lora` to `None` or disable Turbo to avoid applying the same weights twice. [Legacy v1.0 guide](https://github.com/hdmotionpersonal/REDsMiniMaxOutpaint/blob/v1.0.0/README.md)

## AI agents

**MiniMaxH3VideoOutpaint** extends video borders from two inputs, `source_file` and `canvas`. Ask for a ratio, an exact size or four margins. Check the framing before spending GPU time. Run over HTTP without opening the editor or generating previews.

The Registry package includes the server node. Download the standalone client and skill from the GitHub repository. For dedicated servers, replace the old environment switch with an empty `.agent-only` file before restarting. Sparse installs without the editor select this mode automatically.

[Portable SKILL.md](skills/minimax-video-outpaint/SKILL.md) · [Headless installation and API](skills/minimax-video-outpaint/references/api.md) · [Minimal JSON request](skills/minimax-video-outpaint/references/request.json)

From this repository, print a ready-to-submit graph offline with Python 3.10+.

~~~sh
python skills/minimax-video-outpaint/scripts/outpaint.py clip.mp4 16:9
~~~

Add `--check` to validate the plan on the server. Only `--submit` queues a render. Both nodes are available in a standard installation.

## Installation

Search for [redsminimaxoutpaint](https://registry.comfy.org/nodes/redsminimaxoutpaint) in ComfyUI Manager and select **1.1.2**. For a Git installation, use the command below. Install only one copy.

The [example workflows](examples/) identify the Registry package as `redsminimaxoutpaint` version `1.1.2`. If the editor is missing, open **Install Missing Custom Nodes** in Manager, select the package and restart ComfyUI after installation. If the catalog is stale, refresh it first. Git checkouts may appear as nightly builds.

Run this from the ComfyUI directory for a Git installation.

```sh
git clone --single-branch https://github.com/hdmotionpersonal/REDsMiniMaxOutpaint.git custom_nodes/RedsMiniMaxOutpaint
```

<details>
<summary><b>Already installed from main?</b></summary>

From the ComfyUI directory, open the installed repository and switch to the default branch. Save any local edits first.

```sh
cd custom_nodes/RedsMiniMaxOutpaint
git remote set-branches --add origin codex/v1.1-sliding-window
git fetch origin codex/v1.1-sliding-window
git switch codex/v1.1-sliding-window
git pull --ff-only
```

</details>

Use a ComfyUI build with MiniMax H3 support and OpenCV (`cv2`) in its Python environment. The [bundled runtime](THIRD_PARTY.md) includes ReFrame, the Turbo LoRA loader and H3 LIVE. Install [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) for the two optional memory optimizations. If KJNodes is unavailable, turn off `low_vram_attention` and `chunk_feed_forward` in Advanced.

1. Restart ComfyUI and refresh the browser. Search for **Red'sMiniMaxOutpaint**.
2. Use **Missing model files** above the canvas to download the weights. See [Models](#models-and-sampling) for file locations.
3. Click **Load Video**, select a **24 fps** clip and drag a turquoise edge outward. Scrub through the shot to check the framing.
4. Describe the extension in the prompt. Connect **video → Save Video** and click **Run**.

## Models and sampling

The **Missing model files** panel appears in both modes. Click **Download** next to a file to install it on the ComfyUI server. Downloads run one at a time. The server checks the size and SHA-256 before installing each file. Hover over a failed download for details and select **Retry**.


| Folder under models | Preferred file |
|---|---|
| diffusion_models | minimax_h3_ref2va_pruned_int8_convrot.safetensors |
| loras | ReFrameVideo-H3-LoRA-v1.safetensors |
| loras | minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_20_bf16.safetensors |
| text_encoders | qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors |
| vae | minimax_h3_video_vae_fp16.safetensors |
| vae_approx | taeh3.safetensors (optional preview decoder) |

Model sources · [Comfy-Org H3 weights](https://huggingface.co/Comfy-Org/MiniMax-H3) · [ReFrame Video](https://huggingface.co/VoidEclipseAI/MiniMax-H3-ReFrame-VideoInpainting-LoRA) · [Turbo](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI) · [TAEH3](https://huggingface.co/Kijai/MiniMax-H3-TAE)

Check the selected files manually if the names differ. The base LoRA stays active in Simple mode even when its selector is hidden. Switch to Advanced to check the file and strength. Turbo loads an additional LoRA. The defaults are 12 steps with Turbo and 30 without, BasicGuider, euler_ancestral, simple, denoise 1 and seed 2.

Connect `custom_sampler` to override the sampler selection. Connect `custom_sigmas` to override the scheduler, step counts and denoise strength.

## Editor

[References](#reference-images) · [Sliding windows](#native-h3-sliding-windows) · [Token budget](#h3-token-budget) · [Outputs](#outputs) · [H3 LIVE](#h3-live) · [Memory](#memory-options)

**Simple** opens by default with Turbo and Live Preview enabled and Sliding Window disabled. The prompt shows up to ten lines and scrolls for longer text. It includes the video loader, canvas editor, pixel margins, feather width, prompt, seed, Turbo switch, the active step count and H3 LIVE when enabled. Connected sampler and SIGMAS sockets stay visible.

**Advanced** adds the token budget, feather strength, model and LoRA choices, sampling controls, memory optimizations and preview settings. Switching back to Simple keeps these values active. The workflow saves the selected mode. Hover over a control for help.

Thin lines separate canvas and prompt, models and encoders, sampling, optimizations, sliding windows and live preview. Turning off Turbo, Sliding Window, Live Preview or a memory optimization hides its dependent controls while keeping their values. A connected custom sampler hides the sampler selector. Custom SIGMAS hide the scheduler, denoise and step count. Enable Live Preview in Advanced to bring the player back in either mode.

1. Click **Load Video** and choose an MP4, MOV, MKV, WebM, AVI or M4V clip. ComfyUI uploads it to `input/reds_outpaint` and stores the path in `source_file`. Codec support depends on OpenCV and PyAV.
2. The first frame appears automatically. Scrub through the source without running the graph. The counter shows the frame number, total frames and fps. The editor requests thumbnails on demand. Sampling uses the original frames.
3. Drag the turquoise edges or corners, or enter `left`, `right`, `top` and `bottom` in pixels. New nodes start with zero margins. The first clip gets only the right and bottom padding required for a 32 px grid. A grid-aligned clip fills the canvas exactly. Numeric edits and edge drags snap the final dimensions to that grid. **Reset** keeps only the minimum required padding. **Snap 32** reapplies alignment. An orange outline means the dimensions need adjustment or the canvas has no extension.
4. Set `feather_px` and `feather_strength` (0–100%). A width of 64 px at 50% extends 32 px into the source along expanded edges. Zero turns off the transition.
5. Connect the outputs, check the models and prompt, then click **Run**.

The hatched **Crop** icon turns orange when active. Drag the frame inside the video or move the video past the frame. Negative margins trim the source. Hatching marks excluded pixels. Switching Crop off brings the entire video back inside the canvas, expanding it if necessary. With only cropping and no new space, the node loads the full source and encodes the crop directly with the video VAE, skipping diffusion and live sampling previews.

Choose **Free** for independent edges or lock a ratio for both numeric edits and dragging. Selecting a preset centers the original video and expands only the axis that needs space. The other axis receives only the minimum padding for the 32 px grid. Ratios are approximate on this grid. For example, 736 × 736 at 16x9 becomes 1312 × 736. Free keeps the current margins. **Add custom** accepts positive integer pairs such as 5:4. Presets are stored in this browser. The selected ratio and Crop switch travel with the workflow.

Scroll over the canvas to zoom from 20% to 1600% around the pointer. Drag the video within the padded canvas to reposition it in single pixels. Click either alignment icon to center its axis. Hold for 350 ms to choose left, center or right, or top, center or bottom. For an odd gap the extra pixel goes on the left or top. Middle-drag to pan. Double-click or press the percentage button to fit the canvas. Zoom and pan leave the margins unchanged.

## Reference images

Connect up to three Load Image nodes to `ref_image_1`, `ref_image_2` and `ref_image_3` in either mode. Each socket accepts the first image in a batch. All three are optional.

The clip is always `<Video 1>`. Number pictures in socket order, skipping empty inputs. If only `ref_image_3` is connected, use `<Picture 1>`.

Example with two references

> Extend <code>&lt;Video 1&gt;</code> into the missing areas. Use <code>&lt;Picture 1&gt;</code> for the architecture and <code>&lt;Picture 2&gt;</code> for the lighting.

Qwen and H3 both receive the pictures. The node fits each picture to the output pixel area and rounds dimensions to the H3 grid. Extra references can increase VRAM use and sampling time.

## Native H3 sliding windows

> [!NOTE]
> Experimental in v1.1. Seam quality and memory use on long clips still need validation.

Enable `sliding_window` in its own Advanced section between memory optimizations and live preview. This mode requires a ComfyUI version with MiniMax H3 Context Windows, sequential steps and carry frames. The switch defaults to off. A clip that fits a single planned window uses the regular sampling path.

| Control | Default | Effect |
|---|---:|---|
| `window_frames` | 124 | Maximum source frames per context, rounded down to 17n + 5. |
| `window_overlap` | 39 | Shared frames, rounded up to 17n + 5. Each stride advances at least 17 frames. |
| `sequential_steps` | 4 | Initial steps sampled window by window. Zero starts directly with joint sampling. |
| `carry_frames` | 22 | Tail of the preceding window held during sequential sampling. Rounded up to 17n + 5 and limited by the actual overlap. |
| `fuse_method` | pyramid | Native weighting of overlapping predictions during joint steps. |

The native static schedule moves the last window back to cover the end. For 175 frames and a 124-frame window, the two contexts cover frames 1–124 and 52–175. Their actual overlap is 73 frames. The planner can shorten contexts if the canvas, audio, prompt, reference pictures and smallest video guide would exceed the attention limit. Short contexts below 124 frames may reduce temporal consistency.

Each context uses matching source frames with gray padding for both Qwen and the video reference. The planner reserves the largest rounded audio span across the windows. The node checks the packed H3 layout against the backend ceiling for each context. The reference budget applies separately to each guide.

The node assembles a single source latent before sampling. In the overlap it uses the VAE encode with more context at each position. Native H3 then samples one shared AV timeline with the original outpaint mask and a single initial noise field. FreeNoise is disabled. During the sequential phase H3 carries the previous prediction into the next window. Joint steps fuse predictions at each step. With 12 steps and 4 sequential steps, each window gets 4 initial steps followed by 8 joint steps. Selecting all steps as sequential skips joint fusion. H3 LIVE shows the full timeline, including unprocessed areas, and labels the current window or Joint phase.

The reader scans the clip once for frame count and audio, then decodes into a rolling RGB buffer. Builds without the internal video iterator load the source in full. The complete latent, masks, window conditionings and sampler state still use memory proportional to clip length. The output uses original audio. Trim any repeated end frames after decoding.

## H3 token budget

In Advanced, find the `token_budget` slider directly above `text_encoder`. It controls the conditioning video alone, from 1 token in increments of 1. The default is 85,000. Hover over the slider to check the SageAttention status and current upper bound.

| ComfyUI backend | Slider maximum |
|---|---:|
| SageAttention with unverified fix | 99,000 |
| SageAttention with verified 64-bit Q/K offsets | 199,000 |
| SageAttention disabled | 300,000 |

The node checks both Triton kernels for the changes in [SageAttention #387](https://github.com/thu-ml/SageAttention/pull/387). Restart ComfyUI after upgrading the package. The CUDA V path has a [separate overflow risk](https://github.com/kijai/ComfyUI-KJNodes/pull/748). These limits do not guarantee enough VRAM. When loading a workflow on a system with a lower maximum, the editor caps the saved value.

The backend caps the entire sequence. At run time, the node reserves tokens for the output video and audio, prompt, media labels and reference pictures. Each 32 × 32 cell of the video reference costs one token per latent time slice and one per Qwen frame pair. The reference gets the smaller of the slider allowance and the remaining backend capacity. Values below one cell round up to one cell. Qwen expands a 32 x 32 input to 64 x 64 internally, so the minimum for 52 latent slices and 8 frame pairs is 84 tokens. If the reference exceeds its allowance, the node scales both reference dimensions by the square root of the available area fraction, then rounds to the H3 grid and reduces the dimensions further if needed.

Only the conditioning video shrinks. The source canvas, output dimensions, duration, feather settings and reference images stay unchanged. A smaller reference may lose fine details. The node derives the reference directly from the full canvas using H3 sizing rules. The token budget is the only manual size control for the video reference.

The console logs the chosen dimensions and packed token count under `H3 reference`. The node stops before sampling if even a 32 × 32 reference cannot fit or the encoded sequence exceeds the backend limit. For example, with 96,825 fixed tokens, a 99,000 backend limit and 60 tokens per cell, a square reference fits at 192 x 192 with the default setting, 128 x 128 at 1,000 and 32 x 32 at 1.

## Outputs

| Output | Type | Connection |
|---|---|---|
| video | VIDEO | Connect to Save Video for frames with the original audio and frame rate. |
| audio | AUDIO | Video Combine audio input. Clips without a soundtrack get 48 kHz stereo silence matching the source duration. |
| fps | FLOAT | Video Combine frame_rate input. Uses the source frame rate. |
| images | IMAGE | Full RGB frame batch for processing or Video Combine. |
| video_latent | LATENT | VAE Decode or VAE Decode (Tiled) with the H3 video VAE |

Connecting either video or images enables a single tiled decode using the selected video VAE. Both outputs share the same frames. The node removes repeated end frames from the decoded outputs. Latent, audio and fps alone skip final decoding. H3 LIVE is independent. Adding or removing the last decoded connection changes the cache key and can trigger sampling again.

Recreate the node in workflows saved before the grouped layout. When upgrading from a latent-first version, reconnect the outputs by name.

## H3 LIVE

The [bundled KJNodes preview code](THIRD_PARTY.md) receives the predicted x0 at each sampling step through OUTER_SAMPLE. The player works without a separate KJNodes installation.

Click the video to pause or resume. Drag the timeline to seek. The charts show sigma, change in x0 and step time. Hover over a step to inspect it. Click to lock it and click again to unlock. The player keeps its position when a new step arrives. Use a browser with ImageDecoder for frame-level WebP playback controls.

| Setting | Effect |
|---|---|
| live_preview | Enables H3 LIVE. Turning it off uses the standard SamplerCustomAdvanced path. |
| preview_decoder | TAEH3 uses the flat 2D decoder in models/vae_approx/taeh3.safetensors. Latent RGB provides a fallback without weights. |
| preview_frames | Maximum draft frames per step, from 1 to 1,024. Default 12. The available latent time slices and the target preview frame count also cap this value. |
| preview_refine | Enabled by default. Disable to keep the frame cap for both live previews and fps changes. Set preview_frames to 1 with refinement off for a still. |
| preview_fps | Sets the preview rate from 1 to 60 fps while preserving source duration. |
| preview_max_resolution | Limits the longer preview edge in pixels. Set to 0 for native size. |
| preview_jpeg_quality | Controls WebP quality. The original parameter name preserves workflow compatibility. |

Find `preview_frames` and `preview_refine` under `preview_decoder` in Advanced. With refinement off, the player spreads the selected frames over the full source duration. This can lower the effective preview fps.

With refinement enabled on CUDA, TAEH3 first shows a draft limited by `preview_frames` (12 by default), the latent time slices and the requested frame count. For 80 source frames at 24 fps and an 18 fps preview, 12 frames play over 3.33 seconds. The second pass adds 48 frames without restarting playback. If a newer step arrives or the rate changes, refinement stops after the current group of up to eight frames. The draft remains available in history.

Each step saves a looping WebP under `output/reds_outpaint/previews/<run_id>/step_0001.webp`, with the step number in the filename. The full preview frame count is the source duration times preview fps, rounded to the nearest integer. Padding frames are excluded. A five-second clip gives 60 frames at 12 fps or 80 at 16 fps. The node interpolates latent samples before decoding intermediate frames.

Changing fps rebuilds the selected step from its saved x0 and applies the rate to subsequent steps. Earlier steps rebuild on demand. Manual rate changes and CPU decoding use one pass and respect the frame cap when refinement is off.

TAEH3 decodes one frame at a time on CUDA and releases the decoder before WebP encoding. The native PyTorch allocator uses a private preview pool. If CUDA is unavailable or fails, the preview thread decodes on the CPU without changing global device settings. Browsers with ImageDecoder close each frame after drawing it.

The disk cache in `temp/reds_h3_latents` keeps up to 512 MiB of processed snapshots and always retains the latest step. Pending work can temporarily use extra space. Eviction or a server restart prevents rebuilding affected steps.

## Memory options

Both options default to enabled when the corresponding KJNodes are installed. They work independently. Leave them off if those nodes are unavailable.

- `low_vram_attention` groups the 56 attention heads. Set `head_chunks` from 1 to 56, default 8.
- `chunk_feed_forward` splits feed-forward work into 1–64 chunks using `ffn_chunks`, default 8. The split applies above `seq_threshold`, default 4,096 tokens, range 256–262,144.

## Limitations

- Input must be 24 fps. The node does not retime the source. Both canvas dimensions must be multiples of 32. H3 repeats the final frame to reach 17n + 5 frames, with a minimum of five. Trim padding after external latent decoding to keep the original audio in sync. Quality on short clips is unverified.
- The gold band shows the requested gradient. H3 maps nonzero alpha to 32 × 32 cells, so nearby feather settings can produce identical masks. Composite after decoding for an exact blend or pixel-perfect source restoration.
- The source batch and expanded canvas consume system RAM. Start with a short clip.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Only three outputs appear | Check the installed branch, restart ComfyUI, refresh the page and add a fresh node. |
| A saved model fails validation | In Advanced, reselect the installed file. Check subfolder names and any custom LoRAs. |
| The canvas outline is orange | Extend at least one edge. A grid-aligned source starts with zero padding. |
| The source is missing | Check the input paths above or use Load Video to select the clip again. |
| The reference has lost detail | Reduce the window length or the canvas area to free more of the attention budget for the guide. |
| Even the smallest guide exceeds the backend limit | Enable Sliding Window or reduce the canvas size. The output latent alone can exceed the available budget. |
| The result has extra frames | Trim the external latent decode to the source frame count. The built-in video and images outputs already trim it. |

## Development and credits

See [Third-party credits and licenses](THIRD_PARTY.md) for the bundled H3 runtime and preview components.

Run `python tests/agent_check.py /path/to/ComfyUI` for the API contract and CPU-only prompt validation. Run `python tests/check.py /path/to/ComfyUI` with the ComfyUI Python interpreter. The CPU checks cover thumbnails, mask geometry, ReFrame, reference images, token budgeting and preview logic. The optional TAEH3 check uses local decoder weights when available. No diffusion run is required.
