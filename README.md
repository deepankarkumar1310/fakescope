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

Trained and tested on **CIFAKE** (100,000 training and 20,000 test images; real CIFAR-10 photos vs Stable
Diffusion v1.4 images). Run the [Colab notebook](notebooks/train_colab.ipynb) on a free T4 GPU to reproduce
them; it writes every table and figure below into `results/`.

> **Status:** the pipeline is complete and tested; the full-dataset numbers will be added here from the
> Colab run. No figures in this README are estimates.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|
| Spectral logistic regression (baseline) | | | | | | |
| Small CNN | | | | | | |
| ResNet-18 (ImageNet-pretrained) | | | | | | |
| **Dual-stream (proposed)** | | | | | | |

Also produced by the notebook: ROC curves (`results/roc_comparison.png`), confusion matrices, ROC-AUC after
each image change (`results/robustness.md`), a Grad-CAM gallery (`results/gradcam_gallery.png`) and the gate
distribution for real vs fake images (`results/gate_hist.png`).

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
fakescope-train --data-dir <DATA> --model dualstream --epochs 10
fakescope-train --data-dir <DATA> --model resnet18 --pretrained --lr 5e-4
fakescope-baseline --data-dir <DATA>
fakescope-eval --checkpoints runs/dualstream/dualstream.pt runs/resnet18/resnet18.pt --data-dir <DATA>
fakescope-robustness --checkpoints runs/dualstream/dualstream.pt --data-dir <DATA>
```

Score your own images, with heatmaps:

```bash
fakescope-predict photo.jpg --checkpoint runs/dualstream/dualstream.pt --heatmap-dir heatmaps/
```

Run the web demo (upload an image, get a verdict, a heatmap and the pixel/spectrum split):

```bash
FAKESCOPE_CHECKPOINT=runs/dualstream/dualstream.pt python app/app.py
```

Any dataset laid out as `train/{REAL,FAKE}`, optional `val/`, and `test/` works. For deepfake faces, the
notebook's last section trains on *140k Real and Fake Faces* (FFHQ vs StyleGAN) at 128 px.

## How it is built

| Part | File | What it does |
|---|---|---|
| Data | [`data.py`](src/fakescope/data.py) | Folder loading with real = 0 / fake = 1 fixed, stratified validation split, balanced sub-sampling. Only horizontal flips for augmentation: crops, blur and colour jitter can erase the artefacts being detected. |
| Models | [`models.py`](src/fakescope/models.py) | Small CNN, ResNet-18 with a stem adapted to small images, and the dual-stream gated network. |
| Training | [`train.py`](src/fakescope/train.py) | AdamW, cosine learning rate, mixed precision on GPU, best checkpoint by validation ROC-AUC, early stopping. |
| Evaluation | [`evaluate.py`](src/fakescope/evaluate.py) | Accuracy, precision, recall, F1, ROC-AUC, average precision, log-loss, ROC and confusion plots, comparison tables. |
| Robustness | [`robustness.py`](src/fakescope/robustness.py) | Re-scores models after JPEG quality 90/75/50, Gaussian blur, 0.5× downscale and noise. |
| Baseline | [`baseline.py`](src/fakescope/baseline.py) | Logistic regression on the azimuthally averaged power spectrum. |
| Explanations | [`gradcam.py`](src/fakescope/gradcam.py) | Grad-CAM for any of the models, with heatmap overlays. |
| Demo | [`app/app.py`](app/app.py) | Gradio app, deployable to Hugging Face Spaces. |

```
src/fakescope/   package (data, models, train, evaluate, robustness, baseline, gradcam, predict, download)
app/             Gradio web demo
notebooks/       Colab notebook that reproduces every result
tests/           36 pytest tests on a generated mini-dataset, run by GitHub Actions
```

## Limitations

- A detector only knows the generators it was trained on. A model trained on Stable Diffusion v1.4 images
  will be less reliable on newer generators, edited photos or screenshots.
- CIFAKE images are 32×32. Larger photos are shrunk to that size before scoring, so the demo is a learning
  tool, not a forensic verdict. Train on a higher-resolution dataset for real-world use.
- Heavy compression removes much of the high-frequency evidence; the robustness table shows how much.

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
