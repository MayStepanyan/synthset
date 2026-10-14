"""Generate images from a class config, check labels with CLIP, and package a dataset."""
import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config


def main(argv: list[str] | None = None) -> None:
    """Entry point for the `synthset` command."""
    ap = argparse.ArgumentParser(prog="synthset", description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="dataset YAML (default: bundled clothing)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    from .generate import MODELS
    g = sub.add_parser("generate", help="render images into RAW/{class}/; resumes where it stopped")
    g.add_argument("--classes", help="comma-separated class names to generate; default all")
    g.add_argument("--per-class", type=int, default=100,
                   help="target image count per class; existing images count toward it")
    g.add_argument("--model", choices=MODELS, default=MODELS[0],
                   help="sd-turbo is faster but has visibly more artifacts")
    g.add_argument("--size", type=int, default=512, help="generation resolution in px; both models are trained at 512")
    g.add_argument("--steps", type=int, default=2, help="denoising steps; 1-4 for turbo models")
    g.add_argument("--batch", type=int, default=2, help="images per forward pass; raise only with more VRAM")
    g.add_argument("--seed", type=int, default=0, help="run seed; same seed and config reproduce the same images")
    g.add_argument("--raw", type=Path, default=Path("raw"), help="output directory, one subdirectory per class")

    v = sub.add_parser("verify", help="CLIP zero-shot over all classes")
    v.add_argument("--raw", type=Path, default=Path("raw"), help="directory written by generate")
    v.add_argument("--out", type=Path, default=Path("verify.npz"),
                   help="where to save CLIP probabilities and embeddings")

    b = sub.add_parser("build", help="filter, dedupe, balance and split into dataset.npz")
    b.add_argument("--verify-file", type=Path, default=Path("verify.npz"), help="file written by verify")
    b.add_argument("--size", type=int, default=64, help="output image side in px")
    b.add_argument("--train", type=int, default=40, help="train images per class")
    b.add_argument("--test", type=int, default=10, help="test images per class")
    b.add_argument("--dup-thresh", type=float, default=0.95, help="CLIP cosine above which images are duplicates")
    b.add_argument("--seed", type=int, default=0, help="seed for dedupe order and the train/test split")
    b.add_argument("--out", type=Path, default=Path("out"), help="directory for dataset.npz and report.json")

    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    if a.cmd == "generate":
        from .generate import generate, load_pipeline
        generate(load_pipeline(a.model), cfg, cfg.indices(a.classes), a.per_class, a.raw,
                 size=a.size, steps=a.steps, batch=a.batch, seed=a.seed)
    elif a.cmd == "verify":
        from .verify import verify
        y, probs = verify(a.raw, cfg, a.out)
        print(f"{len(y)} images, CLIP agrees on {(probs.argmax(1) == y).mean():.1%}")
    else:
        from .build import build
        build(a.verify_file, cfg, a.out, size=a.size, n_train=a.train, n_test=a.test,
              dup_thresh=a.dup_thresh, seed=a.seed)


if __name__ == "__main__":
    main()
