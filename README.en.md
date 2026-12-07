[日本語](README.md) | **English**

# Identifying the Brand Impersonated by Japanese Phishing Sites When Logos Are Missing or Altered

This repository contains the code for a research project in the university course "Applied Artificial Intelligence: Final Practicum" (fall semester, 2026). **The research is still in progress.**

## Background

Phishing sites copy the screens of real sites wholesale, so the screen alone cannot tell whether a site is real or fake. Image-based detectors therefore first identify which brand a screen imitates, then check whether the URL belongs to that brand's legitimate domain.

The main clue for identifying the brand is the logo. Of the seven major methods evaluated by Ji et al. [2], five rely on logos. However, Ji et al. [2] report that removing the logo lowers the share of phishing pages that Phishpedia [1] detects from 67.7% to 11.4%. In addition, for four of the five Japanese brands most often impersonated, the logo is not in the public reference list of an existing method (checked by the author).

## Objective

Using screens of five Japanese brands (Brands A–E), we measure how well an image classifier trained with **logo-targeted augmentation** identifies the brand of screens whose logo has been removed or altered. We compare it with logo matching and with training that masks random regions.

## Method

- **Input:** screen images in mobile view (390 px wide, the top of the page and one screen down) and desktop view (1280 px wide, the top of the page).
- **Model:** EfficientNet-B0 [3] (ImageNet-pretrained weights from torchvision), fine-tuned on screens captured by the author. No external APIs are used.
- **Output:** one of Brands A–E, or "other". Whether a page is phishing is decided by checking the predicted brand against the domain of the URL.
- **Three training conditions:**
  1. No augmentation.
  2. Logo-targeted augmentation: remove or shrink the logo region.
  3. Random masking: the same size and probability as condition 2, applied to a region that is not the logo.
- **Evaluation:** on screens captured on a different day, we test whether the brand is still identified after the logo is shrunk, removed, blurred, recoloured or replaced by its version from about a year earlier. The metrics are macro F1 and the rate at which "other" screens are misidentified as a target brand.

## Progress (as of 2026-12-07)

- A trial run on public data [2] confirmed that the whole pipeline runs: logo removal → training (three conditions) → evaluation (`outputs/trial_ji_benign/results.json`). These numbers only check that the code works. They are not a performance evaluation.
- Of the 120 target pages, the 65 that can be captured automatically are done. The rest are being saved by hand.
- Training and evaluation will start once capturing is finished.

## Repository layout

```
configs/
  experiment.yaml          experimental settings (input size, training conditions, evaluation transforms, etc.)
  brands.example.yaml      example brand configuration (real brand names and URLs are hidden)
scripts/
  capture_pages.py         captures public pages of the official sites (respects robots.txt)
  trial_ji_benign.py       trial run on public data
src/
  common.py                shared settings and the layout of captured data
  annotate/logo_boxes.py   finds logo positions in saved pages and verifies them against the live screenshots
  augment/logo_ops.py      logo removal/shrinking, and the random-masking control
  models/dataset.py        loads images for training and evaluation
```

## Usage

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium
cp configs/brands.example.yaml configs/brands.yaml   # then fill in the real brand settings
```

Captured images are not included, so this repository alone cannot run training or evaluation.

## Data handling

- Only public pages shown before login are captured. We never log in or enter any data. Pages disallowed by robots.txt are not captured automatically.
- We never connect to phishing sites.
- Captured screens are used only for information analysis (Article 30-4 of the Japanese Copyright Act) and are not published or redistributed. For this reason, this repository does not include the images, the capture log or the real brand settings.
- In presentations and in this repository, the target brands are referred to as Brands A–E.

## References

1. Y. Lin et al., "Phishpedia: A Hybrid Deep Learning Based Approach to Visually Identify Phishing Webpages," USENIX Security 2021. https://www.usenix.org/conference/usenixsecurity21/presentation/lin
2. F. Ji et al., "Evaluating the Effectiveness and Robustness of Visual Similarity-based Phishing Detection Models," USENIX Security 2025. https://www.usenix.org/conference/usenixsecurity25/presentation/ji
3. M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML 2019, PMLR 97, pp. 6105–6114. https://proceedings.mlr.press/v97/tan19a.html

The trial run used data that Ji et al. [2] published on Zenodo (CC BY 4.0). The data itself is not included.

The five brands were chosen by the number of impersonation reports in JPCERT/CC "phishurl-list" (https://github.com/JPCERTCC/phishurl-list).

## License

The code is released under the MIT License (`LICENSE`). The public data used in the trial run [2] remains under its original CC BY 4.0 license.
