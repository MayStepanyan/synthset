"""CLIP zero-shot check of every generated image against all classes."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import Config, slug

CLIP_ARCH = "ViT-L-14"
CLIP_WEIGHTS = "laion2b_s32b_b82k"
CLIP_BATCH = 64


def _text_features(model, tokenizer, names: list[str], templates: list[str]) -> torch.Tensor:
    """One unit-norm embedding per class, averaged over `templates`."""
    feats = []
    for name in names:
        e = model.encode_text(tokenizer([t.format(name) for t in templates]).cuda())
        feats.append((e / e.norm(dim=-1, keepdim=True)).mean(0))
    feats = torch.stack(feats)
    return feats / feats.norm(dim=-1, keepdim=True)


@torch.no_grad()
def verify(raw: Path, cfg: Config, out: Path) -> tuple[np.ndarray, np.ndarray]:
    """Score every image in raw/{class}/ against all classes.

    Saves paths, intended labels, class probabilities and image embeddings to `out`;
    returns (intended, probs).
    """
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=CLIP_WEIGHTS)
    model = model.half().cuda().eval()
    text = _text_features(model, open_clip.get_tokenizer(CLIP_ARCH), cfg.names, cfg.clip_templates)
    logit_scale = model.logit_scale.exp()

    paths, intended = [], []
    for ci, name in enumerate(cfg.names):
        found = sorted((raw / slug(name)).glob("*.png"))
        paths += [str(p) for p in found]
        intended += [ci] * len(found)
    if not paths:
        raise SystemExit(f"no images under {raw}")

    probs, embs = [], []
    for i in range(0, len(paths), CLIP_BATCH):
        x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + CLIP_BATCH]])
        e = model.encode_image(x.half().cuda())
        e = e / e.norm(dim=-1, keepdim=True)
        probs.append((logit_scale * e @ text.T).float().softmax(-1).cpu().numpy())
        embs.append(e.float().cpu().numpy())

    intended, probs = np.array(intended), np.concatenate(probs)
    np.savez(out, paths=np.array(paths), intended=intended, probs=probs, embs=np.concatenate(embs))
    return intended, probs
