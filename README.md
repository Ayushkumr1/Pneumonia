<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0D1117,50:1E3A8A,100:4F46E5&height=170&section=header&text=Chest%20X-Ray%20Pneumonia%20Detection&fontSize=34&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38&desc=MSc%20Thesis%20%E2%80%A2%20Transfer%20Learning%20and%20Data%20Augmentation%20Benchmark&descAlignY=62&descSize=16" width="100%" alt="Chest X-Ray Pneumonia Detection Banner" />

<a href="https://github.com/Ayushkumr1/Thesis-project">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=3000&pause=1000&color=818CF8&center=true&vCenter=true&width=660&lines=5+Pretrained+CNNs+Benchmarked+Across+12+Notebooks;ResNet50+%C2%B7+EfficientNetB0+%C2%B7+VGG16+%C2%B7+InceptionV3+%C2%B7+DenseNet121;MSc+in+Data+Analytics+Thesis+%E2%80%A2+National+College+of+Ireland" alt="Typing SVG" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.12-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Experiments-12%20Notebooks-6E40C9?style=flat-square" alt="12 Notebooks" />
  <img src="https://img.shields.io/badge/Images-5,863%20X--Rays-1F6FEB?style=flat-square" alt="5,863 images" />
  <a href="https://norma.ncirl.ie/id/eprint/7556"><img src="https://img.shields.io/badge/Published%20Paper-NORMA%20%40%20NCI-238636?style=flat-square&logo=googlescholar&logoColor=white" alt="Published Paper" /></a>
  <a href="https://ayushkumr1.github.io/Thesis-project/"><img src="https://img.shields.io/badge/Live%20Interactive%20Demo-GitHub%20Pages-238636?style=flat-square&logo=githubpages&logoColor=white" alt="Live Interactive Demo" /></a>
</p>

</div>

---

## Overview

MSc thesis investigating the impact of **deep learning architectures** and **data augmentation** on classifying **pediatric chest X-rays** (`NORMAL` vs. `PNEUMONIA`). Five pretrained CNN backbones are systematically compared across **two experimental phases** (baseline vs. augmented) and four batch sizes (`4, 8, 16, 32`) using a consistent `180×180` binary classification setup.

> **Published Research:** Read the thesis on [NORMA @ National College of Ireland (eprint 7556)](https://norma.ncirl.ie/id/eprint/7556).

---

## Experimental Matrix

| Dimension | Configuration |
| :--- | :--- |
| **Task** | Binary Classification (`NORMAL` vs. `PNEUMONIA`, `class_mode='binary'`) |
| **Input Resolution** | `180 × 180` pixels |
| **Architectures Benchmarked** | Baseline CNN · `ResNet50` · `EfficientNetB0` · `VGG16` · `InceptionV3` · `DenseNet121` |
| **Phase 1 (Baseline)** | Batch sizes `4, 8, 16, 32` (with and without `steps_per_epoch=100`) |
| **Phase 2 (Data Augmentation)** | Rotation (`20°`), width/height shift (`10%`), zoom (`20%`), horizontal flip, rescale `1/255` |
| **Optimizer & Metrics** | `Adam` · `Accuracy`, `Precision`, `Recall` *(exact values in notebook outputs)* |

---

## Dataset Setup

See `Dataset Link.txt` for the dataset download link. Organize images into:

```text
data/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA%20%2F%20cuDNN-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Anaconda](https://img.shields.io/badge/Anaconda-44A833?style=flat-square&logo=anaconda&logoColor=white)

---

## Repository Layout

```text
Thesis-project/
├── Dataset Link.txt
├── phase1-(batch 4).ipynb                 # Phase 1: Baseline (no augmentation)
├── phase1-(batch 4 steps 100).ipynb
├── phase1-(batch 8 ).ipynb
├── phase1-(batch 8 steps 100 ).ipynb
├── phase1-(batch 16).ipynb
├── phase1-(batch 16 steps 100).ipynb
├── phase1(batch= 32).ipynb
├── phase2(batch 4 DA).ipynb               # Phase 2: Data Augmentation (DA)
├── phase2-(batch 4 steps 100 DA).ipynb
├── phase2-(batch 8  DA).ipynb
├── phase2-(batch 8 steps 100 DA).ipynb
└── phase2-(batch 8 steps 100 DA inc).ipynb
```

---

## Quick Start

```bash
conda create -n chestxray python=3.9 -y
conda activate chestxray
pip install tensorflow==2.12.* numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Update `train_dir`, `val_dir`, `test_dir`, and `batch_size` in the first cell of any notebook and run all cells.

### Generator Excerpt

```python
from keras.preprocessing.image import ImageDataGenerator

image_generator = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    rescale=1./255,
)

train = image_generator.flow_from_directory(
    train_dir,
    target_size=(180, 180),
    batch_size=8,
    class_mode="binary",
)
```

---

## Reproducibility Notes & License

- If you see `"input ran out of data"`, adjust `steps_per_epoch` or use `.repeat()` with `tf.data`.
- For GPU errors in DenseNet/Conv2D layers, verify matching CUDA/cuDNN and TensorFlow 2.12 versions.
- For academic/research use — contact **[Ayush Kumar](https://github.com/Ayushkumr1)** for commercial usage inquiries.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4F46E5,100:0D1117&height=100&section=footer" width="100%" alt="Footer Wave" />
