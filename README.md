# Explainable Image Recognition with Grad-CAM on Oxford-IIIT Pets

Author: 陳冠豫 (Chen KuanYu), student ID 1154807
Course: EEB532 Pattern Recognition, Final Project (Topic 2: Explainable Image Recognition, Grad-CAM)

## Contents
- [Repository structure](#repository-structure)
- [Goal](#goal)
- [Dataset](#dataset)
- [Split](#split)
- [Packages](#packages)
- [How to run](#how-to-run)
- [Results](#results)
- [Limitations](#limitations)
- [Report and presentation](#report-and-presentation)
- [References and credits](#references-and-credits)

## Repository structure
| Required item | Where |
|---|---|
| Final project report | `report/` (`report.pdf`, `index.html`) |
| Reference papers | `papers/` |
| Presentation slides | `slides/` |
| Source code | `colab_notebook/Gradcam_pets_final.ipynb` |
| Experimental results (figures) | `results/` |
| README | this file |

## Goal
Find out which image regions influence the breed prediction of a CNN. Two ImageNet-pretrained models (ResNet18 and MobileNetV3-Large) are fine-tuned on Oxford-IIIT Pet, and Grad-CAM heatmaps are compared for correct vs. incorrect predictions and between the two models. I also implement Grad-CAM myself and verify it against the official library.

## Dataset
Oxford-IIIT Pet (37 breeds: 25 dogs, 12 cats). It is downloaded automatically by `torchvision.datasets.OxfordIIITPet`. Segmentation masks (trimaps) are used to measure how much of the heat falls on the animal.

## Split
The official trainval part is split 80/20 with a fixed seed (42): 2,944 training / 736 validation images. The official test part (3,669 images) is evaluated once.

## Packages
Python 3, PyTorch, torchvision, grad-cam (pytorch-grad-cam), numpy, matplotlib, Pillow. Versions (Google Colab): torch 2.14.1+cu130, torchvision 0.29.1+cu130, grad-cam 1.5.7.

## How to run
1. Open [`colab_notebook/Gradcam_pets_final.ipynb`](colab_notebook/Gradcam_pets_final.ipynb) in Google Colab (File → Upload notebook; select a GPU runtime).
   To read the notebook with all cells and outputs without running it, open it in [nbviewer](https://nbviewer.org/github/KuanYuChen10/Chen-KuanYu_s1154807/blob/main/colab_notebook/Gradcam_pets_final.ipynb). GitHub's own preview stops after cell 10 because the file is large (19 MB because of the saved figures); the file itself is complete.
2. Run all cells from top to bottom. Weights, training logs and figures are saved to `MyDrive/gradcam_pets/`. If saved weights exist there, training is skipped; otherwise both models are trained (about 8 epochs each). Re-training on a different GPU can give slightly different numbers.

## Results
Test accuracy (3,669 images, one training run each):
- ResNet18: 3,245 / 3,669 = 88.44% (best epoch 7)
- MobileNetV3-Large: 3,185 / 3,669 = 86.81% (best epoch 5)

Both correct 3,019; only ResNet18 correct 226; only MobileNetV3 correct 166; both wrong 258.

Findings:
- Both models look at the animal, not the background (peak of the heatmap on the animal in more than 98% of test images).
- Wrong predictions still have the heat on the animal; most errors are between look-alike breeds of the same species.
- No clear case of a correct prediction with the heat off the animal was found (2 of 3,238 below the animal-size baseline).
- My own Grad-CAM matches the official library (max difference about 1e-6).

Examples and figures are in `results/`:
- [learning_curves.png](results/learning_curves.png): training loss and validation accuracy
- [verify_resnet18.png](results/verify_resnet18.png), [verify_mobilenet_v3_large.png](results/verify_mobilenet_v3_large.png): own Grad-CAM vs. official
- [cmp_both_correct.png](results/cmp_both_correct.png), [cmp_disagree.png](results/cmp_disagree.png), [cmp_both_wrong.png](results/cmp_both_wrong.png): heatmaps of both models
- [why_wrong_resnet18.png](results/why_wrong_resnet18.png), [why_wrong_mobilenet.png](results/why_wrong_mobilenet.png): predicted-class vs. true-class heatmaps
- [correct_but_off_object.png](results/correct_but_off_object.png), [correct_but_off_object_v2.png](results/correct_but_off_object_v2.png): correct predictions with the lowest heat share on the animal

## Limitations
Grad-CAM shows where the model looks, not which feature it uses. Heatmaps are coarse (7×7 feature maps). The two models use different target layers. Each model was trained once. No multi-layer comparison.

## Report and presentation
- Final report: [`report/report.pdf`](report/report.pdf)
- Report (web page): https://kuanyuchen10.github.io/Chen-KuanYu_s1154807/report/
- Reference papers: [`papers/`](papers/) (These papers are copyrighted by their authors and are included only as course references)
- Slides: [`slides/`](slides/) (PowerPoint and PDF)

## References and credits
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," ICCV 2017. https://arxiv.org/abs/1610.02391
- J. Gildenblat and contributors, pytorch-grad-cam (MIT license), https://github.com/jacobgil/pytorch-grad-cam. Used as the reference implementation; my own Grad-CAM function is checked against it.
- O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and Dogs," CVPR 2012 (Oxford-IIIT Pet).
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016; A. Howard et al., "Searching for MobileNetV3," ICCV 2019.
- AI tools were used to assist with coding; I reviewed and can explain all code.
