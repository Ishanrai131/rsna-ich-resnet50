"""Configuration defaults, YAML loading and validation."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

from .utils import parse_scalar, set_by_path

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    "data": {
        "image_root": "data/stage_2_train_images",
        "image_size": 256,
        "windows": [[40.0, 80.0], [80.0, 200.0], [600.0, 2800.0]],
        "imagenet_norm": True,
        "hflip": True,
        "affine_degrees": 10.0,
        "affine_translate": 0.05,
        "affine_scale": 0.1,
        "noise_std": 0.0,
        "num_workers": 8,
    },
    "model": {"arch": "resnet50", "pretrained": True, "dropout": 0.0},
    "train": {
        "epochs": 12,
        "batch_size": 64,
        "lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "warmup_epochs": 1.0,
        "grad_clip": 1.0,
        "amp": True,
        "amp_dtype": "float16",
        "cudnn_benchmark": False,
        "pos_weight": None,
        "monitor": "log_loss_weighted",
        "patience": 4,
        "max_steps": 0,
        "eval_batch_size": 128,
        "log_every": 50,
    },
    "eval": {
        "batch_size": 128,
        "bootstrap_reps": 200,
        "tta": False,
        "enforce_any": False,
        "any_weight": 2.0,
    },
}

AMP_DTYPES = ("float16", "bfloat16")

MONITOR_METRICS = (
    "log_loss_weighted",
    "log_loss_any",
    "log_loss_mean",
    "auc_any",
    "auc_macro_subtypes",
)


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def validate_config(cfg: Dict[str, Any]) -> None:
    windows = cfg["data"]["windows"]
    if not isinstance(windows, (list, tuple)) or len(windows) != 3:
        raise ValueError("data.windows must contain exactly 3 (center, width) pairs")
    for window in windows:
        if len(window) != 2 or float(window[1]) <= 0:
            raise ValueError(f"invalid window {window!r}: expected (center, width) with width > 0")
    if int(cfg["data"]["image_size"]) < 32:
        raise ValueError("data.image_size must be at least 32")
    if float(cfg["data"].get("affine_degrees", 0.0)) < 0:
        raise ValueError("data.affine_degrees must be >= 0")
    if float(cfg["data"].get("affine_translate", 0.0)) < 0:
        raise ValueError("data.affine_translate must be >= 0")
    affine_scale = float(cfg["data"].get("affine_scale", 0.0))
    if not 0.0 <= affine_scale < 1.0:
        raise ValueError("data.affine_scale must be in [0, 1)")
    if float(cfg["data"].get("noise_std", 0.0)) < 0:
        raise ValueError("data.noise_std must be >= 0")
    if cfg["model"]["arch"] != "resnet50":
        raise ValueError(f"unsupported model.arch {cfg['model']['arch']!r}; only 'resnet50' is implemented")
    if cfg["train"]["monitor"] not in MONITOR_METRICS:
        raise ValueError(f"train.monitor must be one of {MONITOR_METRICS}")
    if float(cfg["train"]["epochs"]) < 1:
        raise ValueError("train.epochs must be >= 1")
    if float(cfg["train"]["lr"]) <= 0:
        raise ValueError("train.lr must be > 0")
    amp_dtype = str(cfg["train"].get("amp_dtype", "float16"))
    if amp_dtype not in AMP_DTYPES:
        raise ValueError(f"train.amp_dtype must be one of {AMP_DTYPES}, got {amp_dtype!r}")
    pos_weight = cfg["train"].get("pos_weight")
    if pos_weight is not None:
        if not isinstance(pos_weight, (list, tuple)) or len(pos_weight) != 6:
            raise ValueError("train.pos_weight must be null or a list of 6 positive numbers")
        for value in pos_weight:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"train.pos_weight entries must be finite positive numbers, got {value!r}")
    if int(cfg["eval"]["bootstrap_reps"]) < 0:
        raise ValueError("eval.bootstrap_reps must be >= 0")


def load_config(
    path: Optional[Path] = None,
    overrides: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Load defaults, merge a YAML file and apply ``key=value`` overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            user_cfg = yaml.safe_load(handle) or {}
        if not isinstance(user_cfg, dict):
            raise ValueError(f"{path}: top level must be a mapping")
        cfg = deep_merge(cfg, user_cfg)
    for item in overrides or []:
        key, sep, value = str(item).partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override must look like key=value, got {item!r}")
        set_by_path(cfg, key.strip(), parse_scalar(value))
    validate_config(cfg)
    return cfg
