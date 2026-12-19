# Video outpainting in ComfyUI

For generative video border extension, uncropping or reframing with MiniMax H3, use [the portable skill](skills/minimax-video-outpaint/SKILL.md). The API node is MiniMaxH3VideoOutpaint. Its two required inputs are source_file and canvas.

[HTTP contract](skills/minimax-video-outpaint/references/api.md) · [Minimal request](skills/minimax-video-outpaint/references/request.json) · [Python client](skills/minimax-video-outpaint/scripts/outpaint.py)

The client prints a graph offline by default. Use --check to plan on an authorized server. Only --submit queues a job. Keep the prompt ID and check history before any retry.
