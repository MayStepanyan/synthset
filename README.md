# synthset

Builds image classification datasets from a YAML class list: generates images with SDXL-Turbo, keeps
only those whose label CLIP agrees with, and writes a balanced train/test split.

Classes are organised in groups of look-alikes, so the dataset suits noisy-label experiments:
within-group label flips look like real annotation mistakes.

![clothing example](examples/grid.jpg)

## Install

```bash
uv venv -p 3.10 && uv pip install -e .
```

Runs on a 4 GB GPU: SDXL-Turbo UNet weights are stored in fp8 and the text encoders run on the CPU.

## Usage

```bash
synthset --config my_classes.yaml generate --per-class 100   # raw/{class}/*.png + meta.jsonl; resumable
synthset --config my_classes.yaml verify                     # CLIP zero-shot -> verify.npz
synthset --config my_classes.yaml build --size 64            # out/dataset.npz + out/report.json
```

Without `--config`, the bundled clothing set is used. Top up weak classes by re-running `generate` with a
higher `--per-class` and `--classes a,b`; existing images are kept.

## Config

```yaml
groups:                       # group -> class -> variants (null: the class name itself)
  canines:
    wolf: [grey wolf, timber wolf]
    coyote:
scenes:                       # templates with {item}; per-group lists override `default`
  default: ["wildlife photo of a {item}", "a {item} in a zoo enclosure"]
modifiers: [young, old]       # optional, put before the variant
framing: whole animal in frame  # optional, added to every prompt
styles: [golden hour, overcast]  # optional, appended to every prompt
clip_templates: ["a photo of a {}."]  # optional
```

Examples: [`configs/clothing.yaml`](src/synthset/configs/clothing.yaml) (25 classes, 7 groups) and
[`configs/animals.yaml`](src/synthset/configs/animals.yaml).

## Output

`dataset.npz`: `x_train`, `y_train_clean`, `x_test`, `y_test`, `classes`, `groups`, `group_names`,
`clip_probs_train` (per-image CLIP class probabilities, usable for instance-dependent noise) and the
source paths. `report.json` lists per class how many images were generated, passed CLIP, and survived
deduplication, plus the most common confusion.

On the clothing set, 87% of images passed; most rejections were within-group (jeans → chinos,
sweatshirt → sweater). Clean labels are CLIP's judgment, so a solution using CLIP features can recover
them almost exactly.

## Throughput (RTX 3050 Laptop, 4 GB, 512px)

| Model | Steps | img/s |
|---|---|---|
| SDXL-Turbo, fp8 UNet (default) | 2 | ~0.8 on the GPU; ~0.5 end to end, bound by CPU text encoding |
| SD-Turbo (`--model sd-turbo`) | 1 | ~1.8, more artifacts |

## License

SDXL-Turbo is under the [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md):
commercial use requires registration and is free below USD 1M annual revenue; you own the outputs.
