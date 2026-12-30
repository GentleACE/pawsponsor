# PawSponsor — AI Sponsor Engine

> Kaggle [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) submission — a zero-server digital fundraising system backed by two in-browser ONNX models.

**Live demo**: https://rough-surf-7602.1614321813.workers.dev/ *(Cloudflare)* · Mirror: https://gentleace.github.io/pawsponsor/ *(GitHub Pages, direct access from CN networks)*

## What it is

PawSponsor ranks shelter pets by predicted adoption urgency (long-wait risk first), computes a photo-quality score live in the browser, and converts attention into **concrete, itemized sponsorship** ($15 weekly food / $30 vaccine shot / $80 spay-neuter). Sponsorship confirmation drives a share loop (`?ref=` referral landing) to grow donors. Payment hooks are sandbox-simulated (allowed per competition rules).

- **M1 Urgency model** — LightGBM (400 trees/31 leaves) on **154 features**: 24 tabular (profile + sentiment JSON stats) + 64 text TF-IDF→SVD(description) + photo features (M2 logits → ridge score + PCA64). GroupKFold(5) by RescuerID (honest split, no rescuer leakage). **OOF P@100 = 0.914** (long-wait precision in top-100 vs 0.497 random), AUC 0.698, Spearman 0.408 (5-seed means).
- **M2 Photo score** — EfficientNet-B0 @384px, frozen weights, hflip TTA → 1000-dim logits → ridge head. **OOF RMSE 18.255** vs 20.59 naive-mean baseline (feature recipe after Pawpularity 1st-place solution). Photo score is a *secondary ranking signal + actionable rescue hint* ("Needs Photo Boost"), not a fundraising predictor.
- **Feature-layer synergy** — M2's logits feed M1 directly (photo_pred + has_img + PCA64), so uploading a new photo or editing the description text re-ranks the list live.
- **All inference client-side** — first paint ~4.2 MB (M1 + text/PCA assets), M2 10.6 MB lazy-loaded. **Server inference cost $0**; hosting on free static tier. Estimated **$0.013/user/month → 24× margin** at 1,000 MAU (M+R Benchmarks 2025 conversion baseline).

## Validation discipline (see `experiments/`)

Every experiment is pre-registered (protocol written before results) with GroupKFold by RescuerID:

- `exp001–006` — baselines, leakage quantification (random KFold inflates kappa by +0.076), feature-family ablation under both classification and regression objectives
- `exp007–008` — Pawpularity CNN exploration, near-duplicate photo leakage probe (union-find over perceptual hashes → grouped split)
- `exp009–010` — deployment export alignment; small-capacity generalization finding
- `exp011–013` — cost accounting, bot-guard synthetic demo, robustness (3-seed, ONNX alignment, RidgeCV alpha stability)
- `exp014–018` — regression-objective ablation → TF-IDF+SVD text features → photo-feature synergy → fp16 train/deploy consistency retrain (E2E drift 0.220 → 0.030)

Honest limitations: fp16 photo features (browser) vs training pipeline; canvas `drawImage` interpolation differs from `cv2.INTER_AREA`; synthetic bot traffic (rule demo, not a production anti-fraud claim); `workers.dev` requires a proxy from mainland China networks.

## Repo layout

```
app/mvp/            live site (index.html + ONNX models + demo data + _headers)
src/                feature builder, EDA, demo-data generator
experiments/        pre-registered experiments (code + protocol + results + figures)
reports/            weekly reports: PRD, EDA, triage, pawpularity, cost, upgrades
tests/smoke.md      smoke checklist (8 fallbacks + 5 boundary cases)
```

Training data: official competition starter datasets (PetFinder Adoption Prediction, Pawpularity) — download via Kaggle, see each experiment's note.

## Reproduce

```bash
python experiments/exp018_m1v21_fp16/exp018_m1v21_fp16.py   # fp16 logits -> retrain -> export -> e2e check
python experiments/exp014_reg_ablation/exp014_reg_ablation.py  # regression-objective feature ablation
python experiments/exp011_cost/exp011_cost.py                # cost accounting
```

Requires Python 3.13 + lightgbm/sklearn/torch (see imports). GPU optional (only for feature extraction).
