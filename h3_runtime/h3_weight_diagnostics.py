# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 MiniMax H3 Audio T8 contributors
# Adapted for Red'sMiniMaxOutpaint on 2026-12-13. See THIRD_PARTY.md.
from __future__ import annotations

import json


def describe_h3_payload(keys, metadata=None):
    keys = sorted(str(key) for key in keys)
    metadata = dict(metadata or {})
    requirements = []
    native_pdd_steps = None
    try:
        config = json.loads(metadata.get("config", "null"))
        transformer = config.get("transformer") if isinstance(config, dict) else None
        steps = transformer.get("pdd_steps") if isinstance(transformer, dict) else None
        if type(steps) is int and steps > 1:
            native_pdd_steps = steps
    except (TypeError, ValueError):
        # Malformed or unrelated metadata is not a model selection gate.
        pass
    if (str(metadata.get("hyperflow", "")).lower() == "true"
            or "hyperflow_sigmas" in metadata
            or any("endpoint_time_embedder" in key for key in keys)):
        requirements.append({"kind": "hyperflow", "runtime": "two_time_embedder_and_trained_sigma_grid",
                             "ordinary_lora_is_complete": False})
    if (metadata.get("adapter_type") == "MiniMax-H3-PDD"
            or any(key.startswith("pdd.final_layer.") for key in keys) or native_pdd_steps is not None):
        requirement = {"kind": "pdd", "runtime": "dynamic_av_heads_and_pdd_schedule",
                       "ordinary_lora_is_complete": False}
        if native_pdd_steps is not None:
            requirement.update(representation="native_stacked_heads_metadata", declared_pdd_steps=native_pdd_steps,
                               verified=False, evidence="explicit_config_metadata_not_weight_or_execution_validation")
        requirements.append(requirement)
    if any(key.endswith(".attn.to_gate_compress.set_weight") for key in keys):
        requirements.append({"kind": "fastvideo_vsa", "runtime": "vsa_compression_gate_attention",
                             "ordinary_lora_is_complete": False})
    merge_evidence = []
    # Only explicit merge declarations count. A file named "turbo" is not evidence.
    for key in ("merged_loras", "merged_adapters", "t8_merged_adapters", "merge_recipe"):
        value = metadata.get(key)
        if value is not None and any(word in str(value).lower() for word in ("turbo", "hyperflow", "fasth3", "fast_h3", "pdd")):
            merge_evidence.append({"metadata_key": key, "declaration": str(value)[:2048]})
    return {
        "raw_tensor_count": len(keys),
        "special_runtime_requirements": requirements,
        "merged_acceleration": {"declared": bool(merge_evidence), "evidence": merge_evidence,
                                "verified": False, "scope": "file_metadata_declaration_not_weight_validation"},
        "pruned_structure_detected": any("adaln_t_table" in key or "adaln_curve" in key for key in keys),
        "compatibility": "not_established_by_header",
        "identity_policy": "structural_diagnostics_not_unknown_model_gate",
    }


def lora_mapping_diagnostics(converted, key_map, patches, applied):
    """Account for parser-reported keys without pretending registration ran GEMMs."""
    recognized = set()
    for patch in patches.values():
        recognized.update(getattr(patch, "loaded_keys", ()) or ())
    for alias, target in key_map.items():
        bias = str(target).removesuffix(".weight") + ".bias"
        if target in patches:
            for suffix in (".alpha", ".dora_scale", ".w_norm", ".diff", ".set_weight"):
                if alias + suffix in converted:
                    recognized.add(alias + suffix)
        if bias in patches:
            for suffix in (".b_norm", ".diff_b"):
                if alias + suffix in converted:
                    recognized.add(alias + suffix)
    recognized &= set(converted)
    unmapped = sorted(set(converted) - recognized)
    registered = sorted(map(str, applied))
    return {"converted_parser_recognized_tensor_count": len(recognized),
            "converted_unmapped_tensor_count": len(unmapped),
            "converted_unmapped_keys": unmapped,
            "registered_patch_targets": registered,
            "registration_is_execution": False,
            "execution_validation": "not_observed_by_loader",
            "raw_to_converted_counts": "not_bijective_when_qkv_fusion_or_layout_conversion_is_used"}
