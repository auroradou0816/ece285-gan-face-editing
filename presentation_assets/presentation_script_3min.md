# 3-Min Final Presentation Script (ECE 285)

## Slide 1 (0:00-0:20) - Title + Problem
Title: Face Editing with GAN + Segmentation Post-processing

Say:
- We focus on controllable face attribute editing from a single input image.
- The challenge is to change attributes like age or hair while preserving identity and reducing artifacts.

Visual:
- One original face image from `data/`.

---

## Slide 2 (0:20-0:45) - Motivation
Title: Why This Problem Matters

Say:
- Pure latent editing can produce unrealistic boundaries, especially around hair/background.
- Our motivation is to keep edits controllable while improving realism.

Visual:
- A failure case screenshot (if available) or simple diagram: "Latent edit -> artifacts".

---

## Slide 3 (0:45-1:25) - Core Method
Title: Pipeline Overview

Say:
- Step 1: Project image to StyleGAN latent space and apply precomputed translation directions.
- Step 2: Generate edited images for semantic attributes.
- Step 3: Use face segmentation mixup to merge edited region and original context for cleaner boundaries.

Visual:
- Flow chart: Input -> Latent Translation -> Generated Edit -> Segmentation Mixup -> Final Output.
- Mention we used generated outputs under `res/run/output_images`.

---

## Slide 4 (1:25-2:20) - Key Results
Title: Qualitative Results

Say:
- Here we show representative before/after examples.
- We can consistently modify age-related attributes while keeping identity.
- Segmentation post-processing improves visual continuity around non-edited regions.

Visual (use these files):
- `presentation_assets/comparison_1_0_0_0_0_0_1_1_0_0_A_2.png`
- `presentation_assets/comparison_2_0_0_0_0_1_0_2_0_0_A_2.png`
- `presentation_assets/comparison_3_0_0_0_1_0_0_1_0_0_A_2.png`

Optional metric line:
- Processed 72 identities and generated 1731 edited outputs.

---

## Slide 5 (2:20-2:45) - Findings and Limitations
Title: Findings

Say:
- Strength: controllable edits with a practical post-processing stage.
- Limitation: model dependencies and checkpoint compatibility can affect reproducibility.
- Also, quality may vary by attribute and extreme edits can still look less natural.

Visual:
- 2-column: strengths vs limitations.

---

## Slide 6 (2:45-3:00) - Conclusion
Title: Conclusion

Say:
- Our pipeline demonstrates a simple but effective recipe for controllable face editing.
- The main takeaway is: latent translation + segmentation blending gives better visual quality than latent edits alone.
- Future work: stronger identity consistency metrics and faster inference.

Visual:
- One best before/after image + 1-sentence takeaway.

---

## Backup Q&A (not presented unless asked)
- Why no long derivation? Because presentation time is only 3 minutes.
- Why qualitative focus? Editing realism is easier to communicate visually in short demos.
- Future metric suggestions: identity similarity, LPIPS/FID, user preference study.
