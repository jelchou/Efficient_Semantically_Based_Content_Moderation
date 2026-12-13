# Efficient Semantically Based Content Moderation via VLM-Generated Supervision

Code, data splits, and the full paper (including appendices) for:

> **Efficient Semantically Based Content Moderation via VLM-Generated Supervision**
> Jeng-Yu Chou, George Bissias, Diana Freed, Brian N. Levine
> *AAAI 2027 Special Track AI for Social Impact*

**Paper with appendices (PDF):** `paper/efficient_semantically_based_content_moderation_via_vlm_generated_supervision.pdf`

The conference proceedings do not include supplementary materials (e.g., code, data, technical appendices, etc.). This repository hosts the complete version of the paper, so every "Appendix" reference in the published paper points here.

---

## Abstract

We introduce a policy-driven pipeline that leverages synthetic annotations from a high-capacity vision language model (VLM) to serve as weak supervision for fine-tuning a lightweight CLIP model. We curate comprehensive datasets for violence and sexually explicit content and systematically evaluate prompting regimes ranging from precise context-aware class labels to free-form semantic reasoning to isolate the impact of textual abstraction on downstream performance. Our CLIP variants fine-tuned on VLM annotations yield high accuracy gains over the pre-trained model, achieving up to a 32% point improvement on violence classification and a 25% point improvement on adult content classification while delivering a 5.4x inference-time speedup over the VLM and demonstrating increased robustness to shifts in the domain and classification task. Our approach offers a practical and socially responsible framework for large-scale content moderation, especially in settings where labeled data is scarce and ethical or legal constraints restrict direct data handling.

---

## What is in the appendix

| Appendix section | Contents |
|---|---|
| **A. Code and Data Appendix** | |
| A.1 | Violence dataset: source datasets, class counts, example images (Figures 1–2) |
| A.2 | Adult content dataset: source datasets, class counts, negative-class examples (Figure 3) |
| A.3 | Data pre-processing |
| A.4 | Fine-tuning procedure and hyperparameters |
| A.5 | Evaluation details |
| **B. Technical Appendix** | Additional tables (Tables 7–17) that expand on those in the main paper or provide further information, including precision and recall, additional teacher and baseline results, and supplementary experiments |

---

## Repository structure

```
paper/                      Full paper PDF, including appendices
code/
  baseline/                 Pre-trained CLIP, omni-moderation-latest, InternVL3, Qwen2.5-VL inference
  data_preprocessing/       Video conversion, frame extraction, stratified splits, moderation API batch files
  finetune/                 CLIP fine-tuning (class labels and free-form text)
  evaluation/               Evaluation, task-shift evaluation, linear separability (PCA / t-SNE)
  statistical_significance/ Paired bootstrap test with Holm-Bonferroni correction
data/
  violence_data_with_splits.csv
  sexual_data_with_splits.csv
requirements.txt
```

### `code/baseline/`
- `clip_inference.py` / `.sh`: zero-shot classification with pre-trained CLIP models.
- `omnimoderationlatest_batch_inference.py`: classifications from OpenAI's `omni-moderation-latest` on batch `.jsonl` files.
- `internvl3_inference.py` / `.sh` and `qwen25vl_inference.py` / `.sh`: gets teacher VLM outputs for the Class Label Generation (−ctx) prompt. The prompts can be edited in these scripts to produce the other annotation types (Class Label Generation +ctx, Reasoning Generation ±ctx).

### `code/data_preprocessing/`
- `convert_mp4.py` / `.sh`: convert videos in a directory to mp4.
- `frame_extraction.py` / `.sh`: compute video length, assess frame quality, and extract frames.
- `split_data.py` / `.sh`: train/validation/test split.
- `create_jsonl_for_omnimoderationlatest.py` / `.sh`: split test data into batches for the OpenAI Moderation API.

### `code/finetune/`
Custom `pl.LightningModule` and `Dataset` classes for image-text pairs.
- `finetune_clip_nonunique_text.py` / `.sh`: fine-tuning where many images share a class label (ground-truth labels and discrete teacher labels).
- `finetune_clip_unique_text.py` / `.sh`: fine-tuning where each image has its own text (free-form teacher reasoning).

### `code/evaluation/`
- `evaluate_clip_nonunique_text.py` / `.sh`: evaluate a fine-tuned model against ground-truth class labels and store predictions.
- `evaluate_clip_finetuned_on_unique_text_against_abstract_prompt.py` / `.sh` and `evaluate_clip_finetuned_on_nonunique_text_against_abstract_prompt.py` / `.sh`: evaluate fine-tuned models on shifted classification tasks (e.g., "a photo that violates content guidelines").
- `evaluate_clip_pretrained_against_abstract_prompt.py` / `.sh`: the same task-shift evaluation for pre-trained CLIP.
- `linear_separability_clip_*.py` / `.sh`: encode train/test images and produce PCA and t-SNE plots for fine-tuned (unique text, non-unique text) and pre-trained CLIP.

### `code/statistical_significance/`
- `bootstrap_significance_test.py` / `.sh`: paired bootstrap significance test with Holm-Bonferroni correction (α = 0.05) for accuracy and F1.


---

## Typical workflow

1. **Obtain the datasets** and place them where you like.
2. **Pre-process:** convert videos to mp4, extract frames, then split the data (`code/data_preprocessing/`).
3. **Zero-shot baselines:** run CLIP and teacher VLM inference (`code/baseline/`).
4. **Generate teacher annotations:** run the VLM scripts with each of the four prompting configurations (`code/baseline/`).
5. **Fine-tune CLIP** on ground-truth labels and on each synthetic annotation set (`code/finetune/`).
6. **Evaluate** in-domain, sub-domain, all test samples, and task-shift performance (`code/evaluation/`).
7. **Test significance** (`code/statistical_significance/`).

---

## Data

The images are **not** redistributed here. `data/` contains only metadata: file names, source dataset, and the train/validation/test split for each image, so that our splits can be reproduced once you have obtained the source datasets yourself.

> **Note:** the CSVs have no `filepath` column. Add one containing the local absolute or relative path of each image on your machine before running the scripts.
