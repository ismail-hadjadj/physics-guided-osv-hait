"""Strict loading and validation for the canonical OSV v1 configuration."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

from osv.utils.hashing import compute_file_sha256


TOP_LEVEL_KEYS = {
    "protocol_version", "experiment", "data", "preprocessing", "model",
    "synthesis", "s_diff", "loss", "training", "curriculum",
    "checkpoint_selection", "evaluation", "provenance", "smoke", "transfer", "variant",
}


def _require(mapping: Dict[str, Any], keys, section: str) -> None:
    missing = sorted(set(keys) - set(mapping))
    if missing:
        raise ValueError(f"Missing canonical config fields in {section}: {missing}")


def _exact(mapping: Dict[str, Any], keys, section: str) -> None:
    _require(mapping, keys, section)
    unknown = sorted(set(mapping) - set(keys))
    if unknown:
        raise ValueError(f"Unknown canonical config fields in {section}: {unknown}")


def validate_canonical_config(cfg: Dict[str, Any]) -> None:
    """Fail closed on missing, unknown, or scientifically inconsistent fields."""
    unknown = sorted(set(cfg) - TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"Unknown top-level canonical config fields: {unknown}")
    _require(cfg, TOP_LEVEL_KEYS - {"transfer", "variant"}, "root")
    if cfg["protocol_version"] != "canonical-osv-v1":
        raise ValueError("Unsupported protocol_version")

    _exact(cfg["experiment"], ["id", "dataset", "output_root", "split_files"], "experiment")
    data_common = ["train_pairs_per_writer", "validation_pairs_per_type_per_writer",
                   "test_pairs_per_type_per_writer"]
    if "transfer" in cfg:
        _exact(cfg["data"], data_common + ["profiles"], "data")
    else:
        parser = cfg["data"].get("writer_parser")
        parser_fields = (["genuine_glob", "skilled_glob"] if parser == "cedar_filename"
                         else ["inventory_file"] if parser == "sigcomp_manifest" else [])
        _exact(cfg["data"], data_common + ["root", "writer_parser", *parser_fields], "data")
        if not parser_fields:
            raise ValueError(f"Unknown writer_parser: {parser}")
    _exact(cfg["preprocessing"], ["grayscale", "invert", "input_size", "interpolation",
                                   "channels", "imagenet_mean", "imagenet_std"], "preprocessing")
    _exact(cfg["model"], ["backbone", "pretrained", "pretrained_source", "pretrained_sha256", "input_size",
                          "embedding_dim", "freeze_depth", "freeze_patch_embedding",
                          "freeze_cls_token", "freeze_position_embedding", "projection_head",
                          "dropout", "l2_normalization"], "model")
    _exact(cfg["synthesis"], ["enabled", "sigma_0", "gamma", "alpha", "rho", "curvature_sigma",
                                "curvature_epsilon", "curvature_normalization", "derivative_method",
                                "tangent_sigma", "min_segment_length",
                                "dwell_probability", "dwell_radius_min", "dwell_radius_max",
                                "dwell_curvature_threshold", "thickening_curvature_threshold",
                                "base_stroke_width", "thick_stroke_width",
                                "candidate_count", "candidate_seed_stride"], "synthesis")
    _exact(cfg["s_diff"], ["definition", "beta_ssim", "beta_grad", "gradient_epsilon", "sobel_ksize",
                             "selection_strategy", "ranking_fraction", "tie_breaker"], "s_diff")
    _exact(cfg["loss"], ["name", "label_definition", "label_smoothing", "margin_schedule",
                           "fixed_margin", "m_min", "m_max", "k", "t0", "synthetic_weight"], "loss")
    _exact(cfg["training"], ["epochs", "batch_size", "positive_fraction", "optimizer",
                               "learning_rate", "weight_decay", "warmup_epochs", "scheduler",
                               "eta_min", "gradient_clip", "mixed_precision", "curriculum_enabled", "seed",
                               "deterministic_algorithms", "num_workers"], "training")
    _exact(cfg["curriculum"], ["stage_1", "stage_2", "stage_3"], "curriculum")
    _exact(cfg["checkpoint_selection"], ["primary_metric", "secondary_metric", "tertiary_metric",
                                            "direction", "tolerance"], "checkpoint_selection")
    _exact(cfg["evaluation"], ["num_thresholds", "eer_interpolation", "fixed_frr_targets",
                                  "auc_definition", "positive_if_distance_below_threshold",
                                  "threshold_padding", "audit_tolerance"], "evaluation")
    _exact(cfg["provenance"], ["manifest_root", "save_config_snapshot", "hash_algorithm",
                                  "require_clean_git", "forbid_output_overwrite"], "provenance")
    _exact(cfg["smoke"], ["input_size", "epochs", "batch_size", "writer_counts",
                            "images_per_writer", "pairs_per_type_per_writer", "num_thresholds",
                            "model"], "smoke")

    variant = cfg.get("variant")
    if variant is not None:
        _exact(variant, ["kind", "id", "overrides"], "variant")
        if variant["kind"] not in {"ablation", "sensitivity"}:
            raise ValueError("variant.kind must be ablation or sensitivity")
        if not isinstance(variant["overrides"], dict) or not variant["overrides"]:
            raise ValueError("variant.overrides must record every changed field")
    if cfg["model"]["projection_head"] != [192, 256, 128]:
        raise ValueError("Canonical projection_head must be [192, 256, 128]")
    if cfg["model"]["backbone"] != "vit_tiny_patch16_224" or not cfg["model"]["pretrained"]:
        raise ValueError("Canonical model requires ImageNet-pretrained vit_tiny_patch16_224")
    if cfg["model"]["input_size"] != [224, 224, 3] or cfg["preprocessing"]["input_size"] != [224, 224]:
        raise ValueError("Canonical input is 224x224x3")
    if cfg["s_diff"]["definition"] != "beta_ssim*(1-SSIM)+beta_grad*D_grad":
        raise ValueError("Only the canonical two-component S_diff is allowed")
    if abs(float(cfg["s_diff"]["beta_ssim"]) + float(cfg["s_diff"]["beta_grad"]) - 1.0) > 1e-12:
        raise ValueError("S_diff coefficients must sum to one")
    if cfg["loss"]["label_definition"] != {"genuine": 1, "negative": 0}:
        raise ValueError("Pair label definition must be genuine=1, negative=0")
    if cfg["training"]["batch_size"] % 2 or cfg["training"]["positive_fraction"] != 0.5:
        raise ValueError("Canonical batches require an even size and positive_fraction=0.5")
    if cfg["training"]["scheduler"] == "none":
        if cfg["training"]["warmup_epochs"] != 0 or float(cfg["training"]["eta_min"]) != 0.0:
            raise ValueError("scheduler=none requires warmup_epochs=0 and eta_min=0")
    elif cfg["training"]["scheduler"] != "cosine":
        raise ValueError("scheduler must be none or cosine")
    if cfg["training"]["mixed_precision"]:
        raise ValueError("Canonical v1 is float32; mixed_precision must be false")
    if cfg["loss"]["margin_schedule"] == "sigmoidal":
        if cfg["loss"]["fixed_margin"] is not None:
            raise ValueError("sigmoidal margin_schedule requires fixed_margin=null")
    elif cfg["loss"]["margin_schedule"] == "fixed":
        if variant is None or cfg["loss"]["fixed_margin"] is None:
            raise ValueError("fixed margin is permitted only in a declared variant")
    else:
        raise ValueError("margin_schedule must be sigmoidal or fixed")
    if cfg["checkpoint_selection"]["primary_metric"] != "validation_skilled_eer":
        raise ValueError("Canonical primary selector is validation Skilled EER")
    if cfg["checkpoint_selection"]["secondary_metric"] != "validation_combined_eer":
        raise ValueError("Canonical secondary selector is validation Combined EER")
    if cfg["checkpoint_selection"]["tertiary_metric"] != "validation_loss":
        raise ValueError("Canonical tertiary selector is validation loss")
    if cfg["checkpoint_selection"]["direction"] != "minimize":
        raise ValueError("Canonical checkpoint selection direction must be minimize")
    if cfg["evaluation"]["eer_interpolation"] != "linear":
        raise ValueError("Canonical EER interpolation must be linear")
    if cfg["evaluation"]["fixed_frr_targets"] != [0.01, 0.05]:
        raise ValueError("Canonical fixed FRR targets must be [0.01, 0.05]")
    if cfg["evaluation"]["auc_definition"] != "trapezoidal_tpr_vs_far":
        raise ValueError("Unsupported canonical AUC definition")
    if not cfg["evaluation"]["positive_if_distance_below_threshold"]:
        raise ValueError("Canonical distance decisions require positive below threshold")
    if int(cfg["s_diff"]["sobel_ksize"]) != 3:
        raise ValueError("Canonical Sobel kernel size must be 3")
    selected_count = int(round(int(cfg["synthesis"]["candidate_count"]) *
                               float(cfg["s_diff"]["ranking_fraction"])))
    if cfg["s_diff"]["selection_strategy"] == "rank_ascending":
        if selected_count < 1 or selected_count > int(cfg["synthesis"]["candidate_count"]):
            raise ValueError("ranking_fraction selects an invalid candidate count")
        if (variant is None or variant["kind"] != "sensitivity") and selected_count != 1:
            raise ValueError("Canonical base/ablation ranking must select exactly one candidate")
    elif cfg["s_diff"]["selection_strategy"] != "first_candidate" or variant is None:
        raise ValueError("Unsupported hard-negative selection_strategy")
    if cfg["synthesis"]["derivative_method"] != "gaussian":
        raise ValueError("Canonical derivative_method must be gaussian")
    if cfg["synthesis"]["curvature_normalization"] != "segment_max":
        raise ValueError("Canonical curvature normalization must be segment_max")
    if cfg["provenance"]["hash_algorithm"] != "sha256":
        raise ValueError("Canonical hash algorithm must be SHA-256")
    if "transfer" in cfg:
        _exact(cfg["transfer"], ["adaptation", "replicate_seeds", "regimes"], "transfer")
        if cfg["transfer"]["adaptation"] != "none":
            raise ValueError("Canonical transfer permits no target adaptation")
        if sorted(map(int, cfg["transfer"]["replicate_seeds"])) != [42, 43, 44, 45, 46]:
            raise ValueError("Canonical transfer replicate seeds must be 42..46")
        profiles = cfg["data"].get("profiles")
        if not isinstance(profiles, dict):
            raise ValueError("Canonical transfer data.profiles is required")
        for regime in cfg["transfer"]["regimes"]:
            _exact(regime, ["id", "source", "target", "source_split_pattern",
                            "target_split_pattern", "source_writer_limit"], "transfer.regime")
            if regime["source"] not in profiles or regime["target"] not in profiles:
                raise ValueError("Transfer regime references an unknown data profile")
        for name, profile in profiles.items():
            parser = profile.get("writer_parser")
            parser_fields = (["genuine_glob", "skilled_glob"] if parser == "cedar_filename"
                             else ["inventory_file"] if parser == "sigcomp_manifest" else [])
            _exact(profile, ["root", "writer_parser", *parser_fields], f"data.profiles.{name}")
            if not parser_fields:
                raise ValueError(f"Unknown writer_parser in data profile {name}: {parser}")

    stages = [cfg["curriculum"][f"stage_{i}"] for i in (1, 2, 3)]
    expected = [([1, 5], ["random"]), ([6, 10], ["random", "skilled"]),
                ([11, 15], ["random", "skilled", "synthetic"])]
    for stage, (epochs, negatives) in zip(stages, expected):
        _exact(stage, ["epochs", "negatives"], "curriculum.stage")
        if stage["epochs"] != epochs or stage["negatives"] != negatives:
            raise ValueError("Canonical curriculum differs from the frozen 15-epoch schedule")
    _exact(cfg["smoke"]["writer_counts"], ["train", "validation", "test"], "smoke.writer_counts")


def load_canonical_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    validate_canonical_config(cfg)
    cfg["_resolved"] = {"path": str(Path(path).resolve()), "sha256": compute_file_sha256(path)}
    return cfg


def smoke_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return an explicit non-publication fixture override without altering the canonical file."""
    out = copy.deepcopy(cfg)
    smoke = out["smoke"]
    out["preprocessing"]["input_size"] = list(smoke["input_size"])
    out["model"]["input_size"] = [*smoke["input_size"], 3]
    out["training"]["epochs"] = int(smoke["epochs"])
    out["training"]["batch_size"] = int(smoke["batch_size"])
    out["evaluation"]["num_thresholds"] = int(smoke["num_thresholds"])
    out["curriculum"] = {
        "stage_1": {"epochs": [1, 1], "negatives": ["random"]},
        "stage_2": {"epochs": [2, 2], "negatives": ["random", "skilled"]},
        "stage_3": {"epochs": [3, 3], "negatives": ["random", "skilled", "synthetic"]},
    }
    out["_smoke"] = True
    return out


def apply_config_overrides(cfg: Dict[str, Any], overrides: Mapping[str, Any],
                           kind: str, variant_id: str) -> Dict[str, Any]:
    """Resolve a declared experiment variant and retain an auditable override map."""
    out = copy.deepcopy(cfg)
    out.pop("_resolved", None)
    for dotted_path, value in overrides.items():
        parts = dotted_path.split(".")
        target = out
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"Unknown variant override path: {dotted_path}")
            target = target[part]
        leaf = parts[-1]
        if leaf not in target:
            raise ValueError(f"Unknown variant override path: {dotted_path}")
        target[leaf] = value
    out["variant"] = {"kind": str(kind), "id": str(variant_id), "overrides": dict(overrides)}
    validate_canonical_config(out)
    return out
