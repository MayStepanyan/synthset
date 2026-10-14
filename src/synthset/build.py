"""Turn verified images into a balanced train/test split."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Config

DATASET_FILE = "dataset.npz"
REPORT_FILE = "report.json"


def _dedupe(idx: np.ndarray, embs: np.ndarray, thresh: float) -> list[int]:
    """Greedily keep images whose embedding cosine to every kept one is below `thresh`."""
    kept: list[int] = []
    for i in idx:
        if not kept or (embs[kept] @ embs[i]).max() < thresh:
            kept.append(int(i))
    return kept


def _load(paths: np.ndarray, idx: np.ndarray, size: int) -> np.ndarray:
    """Images at `idx` as a uint8 array of shape (n, size, size, 3)."""
    return np.stack([np.asarray(Image.open(paths[i]).convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
                     for i in idx])


def build(verify_file: Path, cfg: Config, out: Path, *,
          size: int, n_train: int, n_test: int, dup_thresh: float, seed: int) -> None:
    """Write out/dataset.npz and out/report.json.

    Keeps images whose CLIP top-1 is the intended class, drops near-duplicates, and takes the same
    number per class. If the smallest class has fewer than n_train + n_test images, every class
    shrinks to that size, keeping the train/test ratio.
    """
    v = np.load(verify_file)
    paths, y, probs, embs = v["paths"], v["intended"], v["probs"], v["embs"]
    pred = probs.argmax(1)
    rng = np.random.default_rng(seed)

    keep, report = [], {}
    for ci, name in enumerate(cfg.names):
        mine = y == ci
        ok = np.flatnonzero(mine & (pred == ci))
        kept = _dedupe(rng.permutation(ok), embs, dup_thresh)
        wrong = pred[mine & (pred != ci)]
        report[name] = {"generated": int(mine.sum()), "clip_ok": len(ok), "kept": len(kept),
                        "top_confusion": cfg.names[np.bincount(wrong).argmax()] if wrong.size else None}
        keep.append(kept)

    per_class = min(n_train + n_test, *map(len, keep))
    if per_class == 0:
        empty = [name for name, k in zip(cfg.names, keep) if not k]
        raise SystemExit(f"no usable images for: {', '.join(empty)}")
    if per_class < n_train + n_test:
        print(f"balancing down to {per_class} per class (smallest class limits it)")
    n_te = round(per_class * n_test / (n_train + n_test))
    tr = rng.permutation([i for k in keep for i in k[:per_class - n_te]])
    te = rng.permutation([i for k in keep for i in k[per_class - n_te:per_class]])

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / DATASET_FILE,
                        x_train=_load(paths, tr, size), y_train_clean=y[tr].astype(np.int16),
                        x_test=_load(paths, te, size), y_test=y[te].astype(np.int16),
                        clip_probs_train=probs[tr].astype(np.float16),
                        classes=np.array(cfg.names), groups=cfg.groups, group_names=np.array(cfg.group_names),
                        src_train=paths[tr], src_test=paths[te])
    (out / REPORT_FILE).write_text(json.dumps(
        {"per_class": per_class, "test_per_class": n_te, "classes": report}, indent=1))
    print(f"{len(tr)} train / {len(te)} test, {size}px -> {out}")
