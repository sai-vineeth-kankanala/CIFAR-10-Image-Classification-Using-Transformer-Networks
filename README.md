# CIFAR-10 Image Classification Using Transformer Networks (Vision Transformer - ViT)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TIMM](https://img.shields.io/badge/TIMM-1.0.28-blue)](https://huggingface.co/timm)
[![Vision Transformer](https://img.shields.io/badge/Model-ViT--Tiny%2F16-purple)](https://arxiv.org/abs/2010.11929)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end deep learning project performing image classification on the **CIFAR-10** dataset using **Vision Transformer (ViT)** architectures implemented in PyTorch and `timm` (PyTorch Image Models).

---

## 📌 Project Overview

Vision Transformers (ViTs) adapt the transformer architecture—originally proposed for natural language processing—to computer vision tasks. Instead of using convolutional filters, ViTs split input images into non-overlapping spatial patches (e.g., $16 \times 16$ pixels), flatten them into 1D vectors, add learnable positional embeddings, and process them through multi-head self-attention layers.

This repository demonstrates fine-tuning a pretrained `vit_tiny_patch16_224` model on the **CIFAR-10** dataset.

---

## 📸 Screenshots & Visualizations

### 1. CIFAR-10 Dataset Sample Grid
Input images resized to $224 \times 224$ pixels and normalized for the Vision Transformer pipeline:

![CIFAR-10 Samples](screenshots/cifar10_samples.png)

---

### 2. Model Accuracy & Loss Curves
Training and testing accuracy/loss curves over training epochs:

| Accuracy Curve | Loss Curve |
| :---: | :---: |
| ![Accuracy Curve](screenshots/vit_accuracy_curve.png) | ![Loss Curve](screenshots/vit_loss_curve.png) |

---

### 3. Confusion Matrix
Class-wise performance evaluation across all 10 CIFAR-10 categories:

![Confusion Matrix](screenshots/confusion_matrix.png)

---

### 4. Model Test Predictions
Sample test set predictions displaying ground truth vs predicted labels with color indicator (Green = Correct, Red = Incorrect):

![Sample Predictions](screenshots/sample_predictions.png)

---

## 🏗️ Architecture Details

- **Base Model**: `vit_tiny_patch16_224` (Pretrained on ImageNet-1k)
- **Patch Size**: $16 \times 16$
- **Input Dimensions**: $3 \times 224 \times 224$
- **Classification Head**: Custom linear layer mapping to 10 CIFAR-10 output classes (`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`)
- **Optimizer**: AdamW ($\text{lr} = 3 \times 10^{-4}, \text{weight decay} = 10^{-4}$)
- **Learning Rate Scheduler**: Cosine Annealing (`CosineAnnealingLR`)
- **Loss Function**: Cross-Entropy Loss (`CrossEntropyLoss`)

---

## 📁 Repository Structure

```
├── Analysis_project Ipynb.ipynb   # Interactive Jupyter Notebook containing full code & analysis
├── run_project.py                  # Main executable script for dataset loading, ViT training & visualization
├── convert_to_py.py               # Converter script to sync notebook code to Python scripts
├── extract_images.py              # Utility script to extract notebook plot outputs
├── requirements.txt               # Dependencies list for setting up environment
├── .gitignore                      # Ignore patterns for data, model weights, and checkpoints
├── screenshots/                   # Directory containing generated visual screenshots & plots
│   ├── cifar10_samples.png
│   ├── vit_accuracy_curve.png
│   ├── vit_loss_curve.png
│   ├── confusion_matrix.png
│   └── sample_predictions.png
└── README.md                      # Comprehensive project documentation
```

---

## 🚀 Getting Started

### Prerequisites & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sai-vineeth-kankanala/CIFAR-10-Image-Classification-Using-Transformer-Networks.git
   cd CIFAR-10-Image-Classification-Using-Transformer-Networks
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training & evaluation script:**
   ```bash
   python run_project.py
   ```

---

## 📊 Results & Performance

- **Pretrained Transfer Learning**: Utilizing `vit_tiny_patch16_224` pretrained features allows rapid convergence on CIFAR-10.
- **Top Validation Accuracy**: $> 90\%$ test accuracy achieved with fine-tuning.
- **Checkpointing**: The model automatically saves the best performing weights to `best_vit_model.pth`.

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).
