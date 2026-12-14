# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 MiniMax H3 Audio T8 contributors
# Adapted for Red'sMiniMaxOutpaint on 2026-12-13. See THIRD_PARTY.md.
"""Single-video ReFrame path from T8 conditioning.py and nodes_reframe.py."""
import math

import node_helpers

from .core import (CANVAS_MULTIPLE, FPS, adapt_canvas, align_frame_count_down,
                   empty_av_latent, resize_image)
from .prompt_tags import prepare_prompt
from .reframe import conditioning_inputs, bind_reframe_latent


def condition(plate, clip, video_vae, prompt, reference_width, images=()):
    _, height, width, _ = plate.shape
    text, _ = prepare_prompt(prompt, {"pictures": len(images), "videos": 1, "audios": 0},
                             source_audio_ordinal=0, prompt_primary_audio_ordinal=0, strict=True)
    items, refs = [], []
    # Match MiniMaxH3ReferenceToVideo: images precede video in both encoders.
    for image in images:
        if image.ndim != 4 or not len(image) or image.shape[-1] < 3:
            raise ValueError("H3 reference images require a nonempty RGB IMAGE batch")
        ih, iw = image.shape[1:3]
        scale = min(1.0, math.sqrt(width * height / (iw * ih)))
        tw, th = (max(CANVAS_MULTIPLE, round(d * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                  for d in (iw, ih))
        picture = resize_image(image[:1], tw, th)
        items.append({"type": "image", "data": picture})
        refs.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                     "latent": video_vae.encode(picture)})
    native, frame_count = empty_av_latent(width, height, plate.model_frames)
    frames = conditioning_inputs(plate, reference_width)
    source_height, source_width = frames.shape[1:3]
    w, h = adapt_canvas(source_width, source_height)
    if source_width * source_height < w * h:
        w = max(CANVAS_MULTIPLE, round(source_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        h = max(CANVAS_MULTIPLE, round(source_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    frames = resize_image(frames, w, h)[:frame_count]
    count = align_frame_count_down(len(frames))
    if count < 5:
        raise ValueError("H3 reference video requires at least five aligned frames")
    frames = frames[:count]
    encoded = video_vae.encode(frames)
    indices = list(range(0, count, FPS // 2))
    items.append({"type": "video", "data": frames[indices], "timestamps": [i/FPS for i in indices]})
    refs.append({"kind": "video", "latent_t": int(encoded.shape[2]), "latent_h": h // 16,
             "latent_w": w // 16, "ref_audio_t": 0, "latent": encoded, "audio_latent": None})
    tokens = clip.tokenize(text, minimax_ref_items=items)
    positive = node_helpers.conditioning_set_values(
        clip.encode_from_tokens_scheduled(tokens), {"minimax_refs": refs})
    del frames, items, tokens
    return positive, bind_reframe_latent(plate, native, video_vae)
