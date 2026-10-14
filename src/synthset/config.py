"""Dataset definition: classes, prompt pools and CLIP templates, read from a YAML file.

Schema (see configs/clothing.yaml):
  groups:          {group: {class: [variants] | null}}  null means the class name is the only variant
  scenes:          {default: [templates], <group>: [templates]}  each template contains {item}
  modifiers:       optional words put before the variant (colors, materials, ...)
  framing:         optional phrase added to every prompt
  styles:          optional phrases appended to every prompt (lighting, camera, ...)
  clip_templates:  optional zero-shot templates, each containing {}
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).with_name("configs")
DEFAULT_CONFIG = CONFIG_DIR / "clothing.yaml"
DEFAULT_CLIP_TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a close-up photo of a {}.",
                          "a photo of the large {}.", "a photo of the small {}."]


@dataclass
class ClassSpec:
    """One label: its group index, sub-type variants and the scene templates it can appear in."""
    name: str
    group: int
    variants: list[str]
    scenes: list[str]


@dataclass
class Config:
    """All classes plus the prompt pools shared across them."""
    classes: list[ClassSpec]
    group_names: list[str]
    modifiers: list[str]
    framing: str
    styles: list[str]
    clip_templates: list[str]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def groups(self) -> np.ndarray:
        return np.array([c.group for c in self.classes])

    def indices(self, spec: str | None) -> list[int]:
        """Class indices for a comma-separated name list; all classes if empty."""
        if not spec:
            return list(range(len(self.classes)))
        return [self.names.index(s.strip().replace("_", " ")) for s in spec.split(",")]

    def prompt(self, ci: int, seed: int) -> str:
        """Deterministic prompt for class `ci`, every random choice drawn from `seed`."""
        r = np.random.default_rng(seed)
        c = self.classes[ci]
        modifier = f"{r.choice(self.modifiers)} " if self.modifiers else ""
        item = modifier + r.choice(c.variants)
        parts = [r.choice(c.scenes).format(item=item)]
        if self.framing:
            parts.append(self.framing)
        if self.styles:
            parts.append(r.choice(self.styles))
        return ", ".join(parts)


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Parse a dataset YAML. Groups without their own scene list use `scenes.default`."""
    cfg = yaml.safe_load(Path(path).read_text())
    scenes = cfg["scenes"]
    classes = [
        ClassSpec(name, gi, variants or [name], scenes.get(group, scenes["default"]))
        for gi, (group, members) in enumerate(cfg["groups"].items())
        for name, variants in members.items()
    ]
    return Config(classes, list(cfg["groups"]), cfg.get("modifiers", []), cfg.get("framing", ""),
                  cfg.get("styles", []), cfg.get("clip_templates", DEFAULT_CLIP_TEMPLATES))


def slug(name: str) -> str:
    """Directory name for a class."""
    return name.replace(" ", "_")
