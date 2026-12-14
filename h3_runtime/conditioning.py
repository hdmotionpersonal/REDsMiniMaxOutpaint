# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 MiniMax H3 Audio T8 contributors
# Adapted for Red'sMiniMaxOutpaint on 2026-12-13. See THIRD_PARTY.md.
"""Single-video ReFrame path from T8 conditioning.py and nodes_reframe.py."""
import logging
import math

import node_helpers

from .core import (CANVAS_MULTIPLE, FPS, adapt_canvas, align_frame_count_down,
                   empty_av_latent, resize_image, video_latent_t)
from .prompt_tags import prepare_prompt
from .reframe import conditioning_inputs, bind_reframe_latent
from .budget import DEFAULT_BUDGET, budget_info


def fit_reference(w, h, fixed, per_cell, budget=DEFAULT_BUDGET):
    # One 32x32 cell per latent time slice and per Qwen frame pair.
    capacity = (budget - fixed) // per_cell
    if capacity < 1:
        raise ValueError(f"H3 needs at least {fixed + per_cell} tokens even with a 32x32 video reference. Limit: {budget}.")
    cols, rows = w // 32, h // 32
    if cols * rows <= capacity:
        return w, h
    scale = math.sqrt(capacity / (cols * rows))
    x, y = max(1, round(cols * scale)), max(1, round(rows * scale))
    while x * y > capacity:
        if x > 1 and (y == 1 or x * rows >= y * cols):
            x -= 1
        else:
            y -= 1
    return 32 * x, 32 * y


def condition(plate, clip, video_vae, prompt, reference_width, images=(), budget=DEFAULT_BUDGET):
    ceiling, backend = budget_info()
    if not 20_000 <= budget <= ceiling:
        raise ValueError(f"Token budget {budget} outside 20000–{ceiling}. {backend}")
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
    count = align_frame_count_down(min(len(frames), frame_count))
    if count < 5:
        raise ValueError("H3 reference video requires at least five aligned frames")
    video, audio = native["samples"].unbind()
    target = video.shape[2] * (width // 32) * (height // 32) + 2 * audio.shape[-1]
    indices = list(range(0, count, FPS // 2))
    pairs = (len(indices) + 1) // 2
    # Tokenize the actual labels, timestamps and prompt with tiny placeholders.
    # Each vision placeholder expands into a grid in Qwen.
    item = {"type": "video", "data": frames[indices, :32, :32], "timestamps": [i/FPS for i in indices]}
    items.append(item)
    probe = clip.tokenize(text, minimax_ref_items=items)
    raw = len(next(iter(probe.values()))[0]) - pairs - len(images)
    picture_cells = sum(r["latent_h"] * r["latent_w"] // 4 for r in refs)
    fixed = target + raw + 2 * picture_cells
    w, h = fit_reference(w, h, fixed, video_latent_t(count) + pairs, budget)
    del probe
    frames = resize_image(frames[:count], w, h)
    encoded = video_vae.encode(frames)
    item["data"] = frames[indices]
    refs.append({"kind": "video", "latent_t": int(encoded.shape[2]), "latent_h": h // 16,
             "latent_w": w // 16, "ref_audio_t": 0, "latent": encoded, "audio_latent": None})
    tokens = clip.tokenize(text, minimax_ref_items=items)
    positive = node_helpers.conditioning_set_values(
        clip.encode_from_tokens_scheduled(tokens), {"minimax_refs": refs})
    actual = (target + max(cond.shape[1] for cond, _ in positive)
              + picture_cells + encoded.shape[2] * (h // 32) * (w // 32))
    logging.info("H3 reference %dx%d, packed tokens %d/%d", w, h, actual, budget)
    if actual > budget:
        raise ValueError(f"H3 encoded sequence has {actual} tokens, exceeding limit {budget}.")
    del frames, items, tokens, item
    return positive, bind_reframe_latent(plate, native, video_vae)
