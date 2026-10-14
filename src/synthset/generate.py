"""Text-to-image pipelines and the resumable generation loop."""
import json
import time
from pathlib import Path

import torch

from .config import Config, slug

SDXL_TURBO_REPO = "stabilityai/sdxl-turbo"
SD_TURBO_REPO = "stabilityai/sd-turbo"
# The stock SDXL VAE produces NaNs in fp16.
SDXL_VAE_FP16_REPO = "madebyollin/sdxl-vae-fp16-fix"
MODELS = ("sdxl-turbo", "sd-turbo")

# Turbo models are distilled to run without classifier-free guidance.
TURBO_GUIDANCE = 0.0
# Per-image seed = run_seed * RUN_STRIDE + class_index * CLASS_STRIDE + image_index.
SEED_RUN_STRIDE = 1_000_000
SEED_CLASS_STRIDE = 10_000
IMAGE_NAME = "{:05d}.png"
META_FILE = "meta.jsonl"


class SDXLTurbo:
    """SDXL-Turbo for 4 GB GPUs.

    UNet weights are stored in fp8 and upcast to fp16 layer by layer; the UNet and VAE stay on the
    GPU and both text encoders run on the CPU, since all three don't fit together. Called like a
    diffusers pipeline.
    """

    def __init__(self):
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline, UNet2DConditionModel

        unet = UNet2DConditionModel.from_pretrained(
            SDXL_TURBO_REPO, subfolder="unet", variant="fp16", torch_dtype=torch.float16)
        unet.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.float16)
        unet.to("cuda")
        vae = AutoencoderKL.from_pretrained(SDXL_VAE_FP16_REPO, torch_dtype=torch.float16).to("cuda")
        self.encoder = StableDiffusionXLPipeline.from_pretrained(
            SDXL_TURBO_REPO, unet=None, vae=None, torch_dtype=torch.float32)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            SDXL_TURBO_REPO, unet=unet, vae=vae, text_encoder=None, text_encoder_2=None, variant="fp16",
            torch_dtype=torch.float16)
        self.pipe.vae.enable_slicing()
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def __call__(self, prompt, **kwargs):
        emb, _, pooled, _ = self.encoder.encode_prompt(prompt, device="cpu", do_classifier_free_guidance=False)
        return self.pipe(prompt_embeds=emb.half().cuda(), pooled_prompt_embeds=pooled.half().cuda(), **kwargs)


def load_pipeline(model: str):
    """Load one of MODELS onto the GPU."""
    if model == "sdxl-turbo":
        return SDXLTurbo()
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained(SD_TURBO_REPO, dtype=torch.float16, variant="fp16").to("cuda")
    pipe.vae.enable_slicing()  # batched VAE decode at 512px overflows 4 GB
    pipe.set_progress_bar_config(disable=True)
    return pipe


def image_seed(run_seed: int, ci: int, j: int) -> int:
    """Seed for image `j` of class `ci`; fixes both the prompt and the diffusion noise."""
    return run_seed * SEED_RUN_STRIDE + ci * SEED_CLASS_STRIDE + j


def generate(pipe, cfg: Config, idxs: list[int], per_class: int, out: Path, *,
             size: int, steps: int, batch: int, seed: int) -> None:
    """Fill out/{class}/ up to `per_class` images, continuing after existing files.

    Each image's prompt and seed are appended to out/{class}/meta.jsonl.
    """
    n_done, t0 = 0, time.time()
    for ci in idxs:
        d = out / slug(cfg.names[ci])
        d.mkdir(parents=True, exist_ok=True)
        start = len(list(d.glob("*.png")))
        with open(d / META_FILE, "a") as meta:
            for j0 in range(start, per_class, batch):
                js = range(j0, min(j0 + batch, per_class))
                seeds = [image_seed(seed, ci, j) for j in js]
                prompts = [cfg.prompt(ci, s) for s in seeds]
                images = pipe(prompt=prompts, num_inference_steps=steps, guidance_scale=TURBO_GUIDANCE,
                              height=size, width=size,
                              generator=[torch.Generator("cuda").manual_seed(s) for s in seeds]).images
                for j, s, p, im in zip(js, seeds, prompts, images):
                    name = IMAGE_NAME.format(j)
                    im.save(d / name)
                    meta.write(json.dumps({"file": name, "seed": s, "prompt": p}) + "\n")
                n_done += len(images)
        print(f"{cfg.names[ci]:>16}: {per_class} images ({n_done / (time.time() - t0):.2f} img/s)", flush=True)
