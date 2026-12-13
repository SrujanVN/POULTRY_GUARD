"""Kaggle-side E1 exploratory trainer. Never writes to models/chicken*.

This script intentionally refuses to run outside Python 3.12 or with package
versions that differ from the frozen E1 config. It trains only on the frozen
v2 train/validation YAML and saves all outputs under runs/e1_exploratory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
import ultralytics
import yaml
from ultralytics import YOLO


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("E1_TRAINING_CONFIG.yaml"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/derived/v2_exploratory"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(f"Python 3.12 required; found {platform.python_version()}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    expected = {"ultralytics": cfg["expected_ultralytics"], "torch": cfg["expected_torch"],
                "torchvision": cfg["expected_torchvision"], "numpy": cfg["expected_numpy"]}
    actual = {"ultralytics": ultralytics.__version__, "torch": torch.__version__.split("+")[0],
              "torchvision": torchvision.__version__.split("+")[0], "numpy": np.__version__}
    mismatch = {k: (expected[k], actual[k]) for k in expected if expected[k] != actual[k]}
    if mismatch:
        raise SystemExit(f"Dependency pin mismatch (expected, installed): {mismatch}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable; enable a Kaggle GPU accelerator")

    data_root = args.data_root.resolve()
    data_yaml = data_root / "dataset.yaml"
    manifest_file = data_root / "manifest.csv"
    if not data_yaml.is_file() or not manifest_file.is_file():
        raise SystemExit(f"Frozen dataset missing under {data_root}")
    data_config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if data_config.get("nc") != 1 or data_config.get("names", {}).get(0) != "chicken":
        raise SystemExit("Unexpected dataset class contract")
    if data_config.get("test"):
        raise SystemExit("Dataset YAML must not define/use a test partition")
    rows = list(csv.DictReader(manifest_file.open(encoding="utf-8", newline="")))
    groups = {"train": set(), "validation": set()}
    for row in rows:
        split = row["split"]
        if split not in groups or row["source_split"] == "test":
            raise SystemExit(f"Unexpected split/source-test row: {row['image_id']}")
        groups[split].add(row["split_group_id"])
        for key, digest_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            fpath = data_root / row[key]
            if not fpath.is_file() or sha256(fpath) != row[digest_key]:
                raise SystemExit(f"Missing file or checksum mismatch: {row[key]}")
        label = (data_root / row["label_path"]).read_text(encoding="utf-8").strip()
        if not label:
            raise SystemExit(f"Empty annotation in training release: {row['image_id']}")
    if groups["train"] & groups["validation"]:
        raise SystemExit("Group leakage detected")

    weights = args.resume if args.resume else Path(cfg["model"])
    if not weights.exists():
        raise SystemExit(f"Initial/resume checkpoint not found: {weights}; add yolo11n.pt to Kaggle input")
    out = Path(cfg["project_dir"])
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": platform.python_version(), "platform": platform.platform(),
        "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "torchvision": torchvision.__version__, "numpy": np.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "installed_distributions": sorted(
            f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()
            if dist.metadata.get("Name")
        ),
        "seed": cfg["seed"], "config": cfg, "data_yaml_sha256": sha256(data_yaml),
        "manifest_sha256": sha256(manifest_file), "initial_or_resume_checkpoint": str(weights),
        "checkpoint_sha256": sha256(weights), "resume": bool(args.resume),
    }
    (out / f"{cfg['run_name']}_run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    model = YOLO(str(weights))
    model.train(
        data=str(data_yaml), epochs=cfg["epochs"], imgsz=cfg["image_size"], batch=cfg["batch"],
        workers=cfg["workers"], device=cfg["device"], seed=cfg["seed"], deterministic=cfg["deterministic"],
        optimizer=cfg["optimizer"], lr0=cfg["lr0"], lrf=cfg["lrf"], weight_decay=cfg["weight_decay"],
        warmup_epochs=cfg["warmup_epochs"], patience=cfg["patience"], save=cfg["save"],
        save_period=cfg["save_period"], val=cfg["val"], plots=cfg["plots"], amp=cfg["amp"],
        cos_lr=cfg["cos_lr"], close_mosaic=cfg["close_mosaic"], project=cfg["project_dir"],
        name=cfg["run_name"], exist_ok=False, resume=bool(args.resume),
    )


if __name__ == "__main__":
    main()
