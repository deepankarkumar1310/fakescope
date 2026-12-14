# FakeScope

**Is this image real or AI-generated? And what gave it away?**

[![CI](https://github.com/deepankarkumar1310/fakescope/actions/workflows/ci.yml/badge.svg)](https://github.com/deepankarkumar1310/fakescope/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepankarkumar1310/fakescope/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

FakeScope is a PyTorch project for detecting AI-generated images. It compares a classical spectral baseline,
a small CNN and a pretrained ResNet-18 with a **dual-stream network** that looks at an image's pixels and at
its Fourier spectrum, and learns how much to trust each. Every prediction comes with a **Grad-CAM heatmap**,
and every model is stress-tested against **JPEG compression, blur, resizing and noise**, the things that happen
to images shared online.

**[Try it in your browser →](https://deepankarkumar1310.github.io/fakescope/)** The model runs on your device
(ONNX Runtime Web), so images are never uploaded.

## Why the frequency spectrum?

Image generators build pictures by repeatedly upsampling small feature maps. Upsampling leaves faint, regular
patterns that are hard to see in the pixels but stand out as peaks and distortions at the high-frequency end
of the spectrum ([Durall et al., 2020](https://arxiv.org/abs/2003.01826);
[Frank et al., 2020](https://arxiv.org/abs/2003.08685)). The dual-stream model gives the network a direct view
of that spectrum alongside the ordinary image.

```mermaid
flowchart LR
    A[RGB image] --> B[Spatial CNN<br/>3 conv blocks]
    A --> C[Grey-scale → 2-D FFT<br/>log magnitude]
    C --> D[Frequency CNN<br/>keeps a 4×4 map of<br/>where energy sits]
    B --> E[Linear → 128]
    D --> F[Linear → 128]
    E & F --> G{{"Gate g = σ(W[s; f])"}}
    G --> H["g·s + (1 − g)·f"]
    H --> I["P(fake)"]
    B -. Grad-CAM .-> J[heatmap]
```

The gate is readable: its mean value says whether a decision leaned on pixel patterns (near 1) or on the
spectrum (near 0). The demo reports it for every image.

## Results

Trained on **CIFAKE** (real CIFAR-10 photos vs Stable Diffusion v1.4 images, 32×32): 90,000 training and
10,000 validation images, scored on the official 20,000-image test set. Run on a free Colab T4 GPU with the
[notebook](notebooks/train_colab.ipynb); full tables, training logs and figures are in
[`results/`](results/README.md).

| Model | Parameters | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Spectral logistic regression (baseline) | 17 | 0.781 | 0.781 | 0.852 |
| Small CNN | 288 k | 0.967 | 0.967 | 0.996 |
| **ResNet-18** (ImageNet-pretrained) | 11.2 M | **0.983** | **0.983** | **0.998** |
| Dual-stream (proposed) | 540 k | 0.968 | 0.968 | 0.995 |

![Grad-CAM gallery: four real and four fake test images with each model's heatmap](results/gradcam_gallery.png)

### What the results show

- **The spectrum alone gets you far.** A 17-parameter logistic regression on the Fourier spectrum reaches
  78% accuracy, so much of the difference between real and generated images shows up in the frequencies.
- **The proposed model did not beat the baselines.** The dual-stream network ties the small CNN (96.8% vs
  96.7%) and trails the pretrained ResNet-18 (98.3%), which has 21× more parameters and ImageNet
  pretraining. On this data, a CNN already learns the frequency clues from pixels on its own.
- **The gate is informative.** The dual-stream model weights its pixel branch at 0.65 on average for real
  images and 0.72 for fakes, and the two distributions are clearly separated
  ([histogram](results/gate_hist.png)): it leans on the spectrum more when an image is real.
- **Compression and noise are not a problem.** At JPEG quality 50 every model keeps a ROC-AUC of at least
  0.986.
- **Blur and resizing broke every model, and augmentation fixes it.** A radius-1 blur or a 2× downscale
  removes the fine detail the detectors rely on: ROC-AUC dropped to 0.73–0.84 and most fakes were labelled
  real (dual-stream F1 0.16). Training with `--augment degrade` fixes this at no cost on clean images
  (below).

### Fixing the blur weakness

`--augment degrade` blurs, rescales or JPEG-compresses a random half of the training images, real and fake
alike, so the damage itself says nothing about the label. Both versions of each model were trained the same
way on the same machine (CPU, 10 epochs, full data) and scored on the same 4,000 test images:

| Change | Small CNN | + augmentation | Dual-stream | + augmentation |
|---|---|---|---|---|
| None (clean) | 0.964 | 0.963 | 0.968 | 0.964 |
| JPEG quality 50 | 0.943 | 0.952 | 0.944 | 0.953 |
| Gaussian blur, radius 1 | 0.609 | **0.927** | 0.537 | **0.926** |
| Downscale to 0.5× and back | 0.612 | **0.926** | 0.531 | **0.923** |

Accuracy at the 0.5 threshold. On the full 20,000-image test set the augmented dual-stream model scores
0.966 accuracy and 0.995 ROC-AUC (0.969 and 0.996 without augmentation). The demo uses this model.
Full table: [`results/`](results/README.md#blurresizejpeg-augmentation-cpu-run-14-dec-2026).

![Accuracy after each change, with and without augmentation](results/robustness_augment.png)

**Next steps:** pretrain the dual-stream branches, and evaluate on higher-resolution images and newer
generators.

## Quick start

```bash
git clone https://github.com/deepankarkumar1310/fakescope.git
cd fakescope
pip install -e ".[data,app,dev]"
```

Download a dataset (prints the folder to pass as `--data-dir`):

```bash
fakescope-download cifake
```

Train, compare and stress-test:

```bash
fakescope-train --data-dir <DATA> --model dualstream --epochs 10 --augment degrade
fakescope-train --data-dir <DATA> --model resnet18 --pretrained --lr 5e-4
fakescope-baseline --data-dir <DATA>
fakescope-eval --checkpoints runs/dualstream/dualstream.pt runs/resnet18/resnet18.pt --data-dir <DATA>
fakescope-robustness --checkpoints runs/dualstream/dualstream.pt --data-dir <DATA>
```

Score your own images, with heatmaps:

```bash
fakescope-predict photo.jpg --checkpoint runs/dualstream/dualstream.pt --heatmap-dir heatmaps/
```

Build the browser demo from a checkpoint (writes `site/model.onnx`; Grad-CAM is computed inside the ONNX
graph, so the page needs no server), then open `site/` with any static file server:

```bash
pip install -e ".[export]"
fakescope-export runs/dualstream/dualstream.pt --out site/model.onnx
python -m http.server -d site 8000
```

Or run the Gradio version on your machine:

```bash
FAKESCOPE_CHECKPOINT=runs/dualstream/dualstream.pt python app/app.py
```

Any dataset laid out as `train/{REAL,FAKE}`, optional `val/`, and `test/` works. For deepfake faces, the
notebook's last section trains on *140k Real and Fake Faces* (FFHQ vs StyleGAN) at 128 px.

## How it is built

| Part | File | What it does |
|---|---|---|
| Data | [`data.py`](src/fakescope/data.py) | Folder loading with real = 0 / fake = 1 fixed, stratified validation split, balanced sub-sampling. Horizontal flips, plus optional blur / rescale / JPEG augmentation (`--augment degrade`) for robustness. |
| Models | [`models.py`](src/fakescope/models.py) | Small CNN, ResNet-18 with a stem adapted to small images, and the dual-stream gated network. |
| Training | [`train.py`](src/fakescope/train.py) | AdamW, cosine learning rate, mixed precision on GPU, best checkpoint by validation ROC-AUC, early stopping. |
| Evaluation | [`evaluate.py`](src/fakescope/evaluate.py) | Accuracy, precision, recall, F1, ROC-AUC, average precision, log-loss, ROC and confusion plots, comparison tables. |
| Robustness | [`robustness.py`](src/fakescope/robustness.py) | Re-scores models after JPEG quality 90/75/50, Gaussian blur, 0.5× downscale and noise. |
| Baseline | [`baseline.py`](src/fakescope/baseline.py) | Logistic regression on the azimuthally averaged power spectrum. |
| Explanations | [`gradcam.py`](src/fakescope/gradcam.py) | Grad-CAM for any of the models, with heatmap overlays. |
| Export | [`export.py`](src/fakescope/export.py) | ONNX export with Grad-CAM written out in closed form, checked against PyTorch in tests. |
| Demo | [`site/`](site/) | Static page running the model with ONNX Runtime Web; resizes exactly like PIL so results match Python. Deployed to GitHub Pages. [`app/app.py`](app/app.py) is a Gradio alternative. |

```
src/fakescope/   package (data, models, train, evaluate, robustness, baseline, gradcam, predict, export, download)
site/            browser demo (HTML/JS + ONNX model), deployed to GitHub Pages
app/             Gradio web demo
notebooks/       Colab notebook that reproduces every result
tests/           43 pytest tests on a generated mini-dataset, run by GitHub Actions
```

## Limitations

- A detector only knows the generators it was trained on. A model trained on Stable Diffusion v1.4 images
  will be less reliable on newer generators, edited photos or screenshots.
- CIFAKE images are 32×32. Larger photos are shrunk to that size before scoring, so the demo is a learning
  tool, not a forensic verdict. Train on a higher-resolution dataset for real-world use.
- Heavy compression removes much of the high-frequency evidence. Augmentation recovers most of the loss from
  blur and resizing (see above), but stronger or unseen edits can still fool the model.

## Data and references

- J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated
  Synthetic Images," *IEEE Access*, 2024. Dataset on
  [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).
- *140k Real and Fake Faces* on [Kaggle](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces).
- R. Durall, M. Keuper and J. Keuper, "Watch your Up-Convolution: CNN Based Generative Deep Neural Networks
  are Failing to Reproduce Spectral Distributions," CVPR 2020.
- J. Frank et al., "Leveraging Frequency Analysis for Deep Fake Image Recognition," ICML 2020.
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization," ICCV 2017.

## License

[MIT](LICENSE) © Deepankar Kumar
