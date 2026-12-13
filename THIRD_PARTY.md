## ComfyUI-KJNodes

Source [kijai/ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes/tree/ab72eda7ffad6280422d71ab7d54d3fb87c0ba18). Copyright Kijai and contributors. Distributed under [GNU GPL v3](LICENSE.KJNodes).

Adapted on 2026-12-13. The sources in preview_override.py, tiny_vae.py, web/preview_override.js and web/preview_override.css derive from nodes/preview_override_node.py, nodes/tiny_vae.py, web/js/preview_override and selected functions in web/js/utility.js. Changes include H3 integration, isolated event and style names, a live speed control, WebP storage and ordered step delivery. The combined distribution is provided under GPL v3.

## MiniMax H3 Audio T8

Source [T8mars/comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/tree/523e1af41530d83bc5e38825d43b8d48430669d3/h3_t8). Copyright (C) 2026 MiniMax H3 Audio T8 contributors. [GPL-3.0-or-later](h3_runtime/LICENSE). The full GPLv3 text is provided in [LICENSE.KJNodes](LICENSE.KJNodes).

Adapted on 2026-12-13. The private h3_runtime package contains frame_grid, selected core and prompt_tags functions, ReFrame plate and latent processing, and the H3 LoRA loader with its mapping diagnostics. The conditioning module specializes conditioning.py and nodes_reframe.py for one video reference, Ref2VA and native audio. The loader reports gate replacement via Python logging. Other node registrations, delivery, recipe inspection and unrelated pipelines are excluded.
