# Results: CIFAKE, Colab T4 run (31 Oct 2026)

Produced by [`notebooks/train_colab.ipynb`](../notebooks/train_colab.ipynb) on a Tesla T4 GPU. Data split:
90,000 training images and 10,000 validation images (a stratified 10% of CIFAKE's training set), and the
official 20,000-image test set. Every number below is copied from that run's output.

## Test set (20,000 images)

| Model | Parameters | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---|---|---|---|---|---|---|
| Spectral logistic regression (baseline) | 17 | 0.7809 | 0.7803 | 0.7819 | 0.7811 | 0.8516 | 0.8270 |
| Small CNN | 287,585 | 0.9674 | 0.9734 | 0.9611 | 0.9672 | 0.9956 | 0.9955 |
| ResNet-18 (ImageNet-pretrained) | 11,169,345 | **0.9826** | **0.9815** | **0.9837** | **0.9826** | **0.9984** | **0.9984** |
| Dual-stream (proposed) | 540,209 | 0.9676 | 0.9674 | 0.9678 | 0.9676 | 0.9953 | 0.9954 |

Fake is the positive class, and the threshold is 0.5. The baseline's 17 parameters are one weight for each of
its 16 spectrum bins, plus a bias.

![ROC curves](roc_comparison.png)

## Robustness: ROC-AUC after each change (4,000 test images, 2,000 per class)

| Change | Small CNN | ResNet-18 | Dual-stream |
|---|---|---|---|
| None (clean) | 0.9949 | 0.9983 | 0.9951 |
| JPEG quality 90 | 0.9945 | 0.9980 | 0.9944 |
| JPEG quality 75 | 0.9949 | 0.9983 | 0.9951 |
| JPEG quality 50 | 0.9879 | 0.9933 | 0.9863 |
| Gaussian blur, radius 0.5 | 0.9834 | 0.9914 | 0.9825 |
| Gaussian blur, radius 1 | **0.8020** | 0.7372 | 0.7328 |
| Downscale to 0.5× and back | **0.8434** | 0.7720 | 0.7866 |
| Gaussian noise, σ = 5 | 0.9937 | 0.9972 | 0.9936 |

Accuracy and F1 at the 0.5 threshold under the two hardest changes:

| Change | Small CNN acc / F1 | ResNet-18 acc / F1 | Dual-stream acc / F1 |
|---|---|---|---|
| Blur, radius 1 | 0.5903 / 0.3185 | 0.6208 / 0.4529 | 0.5430 / 0.1607 |
| Downscale 0.5× | 0.5990 / 0.3344 | 0.5897 / 0.3239 | 0.5380 / 0.1429 |

![Robustness](robustness.png)

## Grad-CAM gallery

Four random real and four random fake test images (top row) with each model's heatmap. All 24 predictions
are correct.

![Grad-CAM gallery](gradcam_gallery.png)

## Dual-stream gate

Mean gate value over 4,000 test images (1 = pixel branch, 0 = spectrum branch):
real images **0.647**, fake images **0.717**.

![Gate distribution](gate_hist.png)

## Training logs

Validation scores per epoch (loss is the training loss). The checkpoint kept is the one with the best
validation ROC-AUC, with ties broken by lower validation log-loss.

| Epoch | CNN loss | CNN val acc | CNN val AUC | ResNet loss | ResNet val acc | ResNet val AUC | Dual loss | Dual val acc | Dual val AUC |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.2184 | 0.9291 | 0.9796 | 0.1622 | 0.9471 | 0.9887 | 0.2208 | 0.9344 | 0.9835 |
| 2 | 0.1574 | 0.9437 | 0.9888 | 0.1029 | 0.9692 | 0.9959 | 0.1568 | 0.9366 | 0.9902 |
| 3 | 0.1385 | 0.9464 | 0.9895 | 0.0777 | 0.9690 | 0.9960 | 0.1365 | 0.9110 | 0.9896 |
| 4 | 0.1237 | 0.9566 | 0.9916 | 0.0615 | 0.9705 | 0.9962 | 0.1232 | 0.9446 | 0.9913 |
| 5 | 0.1116 | 0.9547 | 0.9911 | 0.0428 | 0.9752 | 0.9974 | 0.1089 | 0.9624 | 0.9935 |
| 6 | 0.0988 | 0.9618 | 0.9939 | 0.0275 | 0.9791 | 0.9977 | 0.0975 | 0.9647 | 0.9948 |
| 7 | 0.0877 | 0.9644 | 0.9946 | 0.0158 | 0.9817 | 0.9982 | 0.0844 | 0.9684 | 0.9953 |
| 8 | 0.0766 | 0.9684 | 0.9955 | 0.0079 | 0.9828 | 0.9983 | 0.0743 | 0.9677 | 0.9956 |
| 9 | 0.0695 | 0.9693 | 0.9957 | 0.0040 | 0.9835 | 0.9984 | 0.0651 | 0.9709 | 0.9961 |
| 10 | 0.0648 | 0.9688 | 0.9958 | 0.0025 | 0.9833 | 0.9984 | 0.0608 | 0.9687 | 0.9960 |

Each epoch took 72–85 s on the T4.
