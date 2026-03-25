# GAN-Based Face Editing

Course project repository for semantic face attribute editing with StyleGAN-based latent manipulation and post-processing.

This project focuses on controllable face editing without retraining the GAN. Given an input face image, we project it into latent space, apply attribute directions such as age, hair color, or skin tone, and then refine the edited result with segmentation-based blending.

## Project Summary

- Task: semantic face editing
- Main idea: latent space manipulation in StyleGAN
- Post-processing used in our run: segmentation mixup
- Evaluation: LPIPS, PSNR, MAE, sharpness, and change ratio

## What This Repository Contains

- `apps/`: runnable scripts for projection, editing, pipeline execution, and evaluation
- `pipeline/`: translation and post-processing logic
- `anycostgan/`: GAN backbone and related utilities
- `configs/`: default and experiment configurations
- `tutorial/`: notebooks and reference material

## Dataset

The original dataset comes from the **Inter-Centrales 2022 AI Competition: Ceteris Paribus Face Challenge**.

This repository does **not** include the raw dataset, pretrained model checkpoints, or large generated outputs by default. Those should be downloaded or generated locally.

## Environment Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -e .
pip install -r requirements.txt
```

## Running the Project

### 1. Project images to latent space

```bash
python apps/project_images.py
```

### 2. Launch the editor

```bash
python apps/editor.py
```

### 3. Run the editing pipeline

```bash
FORCE_NATIVE=1 python apps/run_pipeline.py
```

### 4. Evaluate generated outputs

```bash
python apps/evaluate_outputs.py \
  --data_dir data \
  --output_dir res/run/output_images \
  --save_json res/run/eval_summary.json \
  --save_csv res/run/eval_per_attribute.csv
```

## Example Results From Our Run

- Number of input identities: `72`
- Number of edited outputs: `1731`
- Average outputs per identity: `24.04`

Overall evaluation from our latest run:

- LPIPS mean: `0.1802`
- PSNR mean: `25.35`
- MAE mean: `0.0434`
- Change ratio mean: `0.1789`

These numbers come from `apps/evaluate_outputs.py`, which compares each edited image with its original image.

## Notes on Repository Size

To keep the GitHub repository manageable, the following are ignored by `.gitignore`:

- raw datasets
- generated results
- local virtual environments
- large local presentation assets
- downloaded pretrained weights

If you want to publish sample outputs, keep only a small curated subset instead of the full `res/` directory.

## Acknowledgments

This project builds on and adapts ideas or code from:

- Anycost-GAN
- encoder4editing
- face-parsing.PyTorch
- DPT

See `third_party_licenses/` for license information.
