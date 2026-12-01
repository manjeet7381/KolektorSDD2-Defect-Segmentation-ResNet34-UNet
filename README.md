# Industrial Defect Segmentation using ResNet34 U-Net

A deep learning-based industrial surface defect segmentation system using a **ResNet34 encoder and U-Net decoder** built with PyTorch. This project performs pixel-level defect segmentation on the KolektorSDD2 dataset, identifying defective regions in industrial surface images.

The pipeline includes dataset preparation, image-mask processing, model training, evaluation, and prediction. A combined Binary Cross-Entropy (BCE) and Dice loss is used to improve learning under severe foreground-background imbalance.

---

## 1. Project Overview

Automated industrial inspection requires accurately detecting and localizing surface defects such as cracks, scratches, and small imperfections.

Unlike image classification, which predicts whether an image is defective, semantic segmentation predicts the defect location at the pixel level.

This project implements a binary segmentation model that classifies each pixel as either:

- **Background / Normal**
- **Defect**

### Objectives

- Perform pixel-level defect localization.
- Develop a ResNet34-based U-Net segmentation architecture.
- Prepare image and mask pairs for supervised learning.
- Train using combined BCE and Dice loss.
- Evaluate predictions using segmentation metrics.
- Generate predicted masks and visualization overlays.
- Analyze false positives and missed defects.

---

## 2. Project Details

| Attribute | Details |
|---|---|
| Project Type | Industrial Defect Segmentation |
| Dataset | KolektorSDD2 |
| Task | Binary Semantic Segmentation |
| Architecture | U-Net |
| Encoder | ResNet34 |
| Framework | PyTorch |
| Loss Function | BCE + Dice Loss |
| Input Size | 256 × 256 |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Epochs | 50 (maximum) |
| Batch Size | 16 |
| Hardware Acceleration | CUDA GPU |

---

## 3. Dataset

This project uses the **Kolektor Surface-Defect Dataset 2 (KolektorSDD2)**, containing industrial surface images with defects and corresponding annotations.

The dataset includes normal samples and defective samples with pixel-level ground-truth masks.

### Dataset Characteristics

- Industrial surface images.
- Small and irregular defect patterns.
- Severe class imbalance between defect and background pixels.
- Pixel-level ground-truth annotations.
- Normal and defective samples.

### Dataset Structure

```text
KolektorSDD2/
├── train/
│   ├── images/
│   └── masks/
├── test/
│   ├── images/
│   └── masks/
└── processed/
    ├── train/
    ├── val/
    └── test/
```

The dataset preparation script organizes the image-mask pairs and creates training, validation, and test subsets for model development.

Dataset source: https://www.vicos.si/resources/kolektorsdd2/

---

## 4. Dataset Preparation

The original dataset contains images and corresponding defect masks. The dataset preparation pipeline performs:

- Image-mask pairing.
- File validation.
- Dataset organization.
- Train-validation splitting.
- Image resizing.
- Mask preprocessing.
- Directory preparation for model training.

### Dataset Split

The processed dataset is organized into:

| Split | Purpose |
|---|---|
| Train | Learn defect patterns and pixel representations |
| Validation | Monitor training and select model parameters |
| Test | Final model performance evaluation |

The test set is kept separate from training and validation to evaluate generalization on unseen samples.

---

## 5. Model Architecture

### ResNet34 U-Net

The architecture combines the feature extraction capability of ResNet34 with the spatial reconstruction structure of U-Net.

**ResNet34 Encoder**

The encoder extracts hierarchical features from input images, progressing from low-level texture and edge information to higher-level spatial representations.

Residual connections in ResNet help improve gradient propagation and enable effective feature learning through deeper layers.

**U-Net Decoder**

The decoder progressively upsamples feature maps to recover spatial resolution and generate pixel-level defect predictions.

### Architecture Components

| Component | Function |
|---|---|
| ResNet34 Encoder | Extracts hierarchical image features |
| Bottleneck | Captures deep semantic information |
| Upsampling | Restores spatial resolution |
| Skip Connections | Combine encoder features with decoder features |
| Segmentation Head | Produces per-pixel defect logits |
| Sigmoid | Converts logits into pixel probability values |

### Architecture Flow

```text
             INPUT IMAGE
             256 × 256
                  |
                  v
         RESNET34 ENCODER
       Feature Extraction
                  |
                  v
             BOTTLENECK
                  |
                  v
          U-NET DECODER
      + Skip Connections
                  |
                  v
        SEGMENTATION HEAD
                  |
                  v
          SIGMOID ACTIVATION
                  |
                  v
        PIXEL PROBABILITY MAP
                  |
                  v
      THRESHOLDING (0.5)
                  |
                  v
        BINARY DEFECT MASK
```

---

## 6. Loss Function

Industrial defect segmentation datasets contain significantly more background pixels than defect pixels. This imbalance can cause the model to favor predicting background.

To address this issue, the model uses a combined loss function.

### Binary Cross-Entropy Loss (BCE)

Measures pixel-wise difference between predicted probabilities and ground-truth masks.

BCE encourages the model to correctly classify each pixel as normal or defective.

### Dice Loss

Dice loss measures the overlap between the predicted defect region and the ground-truth defect mask.

It helps emphasize defect-region overlap when the foreground is small compared with the background.

### Combined Loss

The training objective combines both losses:

\[
L_{\text{total}} = L_{\text{BCE}} + L_{\text{Dice}}
\]

This combines pixel-wise classification supervision with overlap-based optimization.

---

## 7. Training Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet34 U-Net |
| Input Resolution | 256 × 256 |
| Batch Size | 16 |
| Maximum Epochs | 50 |
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-5 |
| Loss | BCE + Dice |
| LR Scheduler | ReduceLROnPlateau |
| Early Stopping | Patience 10 |
| Mixed Precision | AMP / CUDA |
| Output | Binary defect probability map |

### Training Features

- GPU acceleration
- Automatic mixed precision
- Learning rate scheduling
- Validation loss monitoring
- Early stopping
- Model checkpoint saving
- Training and validation loss tracking

---

## 8. Evaluation Metrics

The model is evaluated using the following segmentation metrics.

| Metric | Description |
|---|---|
| Precision | Fraction of predicted defect pixels that are correct |
| Recall | Fraction of actual defect pixels detected |
| Dice | Overlap between predicted and ground-truth defect masks |
| IoU | Intersection over Union |
| Pixel Accuracy | Percentage of correctly classified pixels |

### Metric Formulas

**Precision**

\[
Precision = \frac{TP}{TP + FP}
\]

**Recall**

\[
Recall = \frac{TP}{TP + FN}
\]

**Dice Coefficient**

\[
Dice = \frac{2TP}{2TP + FP + FN}
\]

**Intersection over Union**

\[
IoU = \frac{TP}{TP + FP + FN}
\]

Where:

- TP = True Positive defect pixels
- FP = False Positive pixels
- FN = False Negative defect pixels

---

## 9. Test Results

### Model Performance

| Metric | Result |
|---|---:|
| Precision | 90.09% |
| Recall | 43.63% |
| Dice Score | 58.79% |
| IoU | 41.63% |
| Pixel Accuracy | 99.80% |

### Results Interpretation

The model achieved 90.09% precision, indicating that most pixels identified as defects were correct.

However, recall was 43.63%, showing that the model missed a considerable proportion of the actual defect pixels.

The pixel accuracy of 99.80% is influenced by the large number of background pixels and therefore does not alone represent defect segmentation quality.

The Dice score of 58.79% and IoU of 41.63% indicate moderate overlap between predicted and ground-truth defect regions.

These results highlight the need for further optimization to improve defect recall and localization.

---

## 10. Prediction and Visualization

The inference pipeline generates defect probability maps and binary segmentation masks.

### Output

- Original input image.
- Predicted defect probability map.
- Binary defect mask.
- Ground-truth mask for comparison.
- Overlay visualization.

### Segmentation Workflow

```text
Input Image
     |
     v
Image Preprocessing
     |
     v
ResNet34 U-Net Inference
     |
     v
Pixel Probability Map
     |
     v
Thresholding
     |
     v
Binary Defect Mask
     |
     v
Visualization / Evaluation
```

---

## 11. Repository Structure

```text
KolektorSDD2-Defect-Segmentation-ResNet34-UNet/
│
├── prepare_dataset.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── README.md
│
├── data/
│   └── processed/
│       ├── train/
│       ├── val/
│       └── test/
│
├── checkpoints/
│   └── best_model.pth
│
└── results/
    ├── metrics/
    ├── predictions/
    └── visualizations/
```

---

## 12. Installation

### Clone the repository

```bash
git clone https://github.com/manjeet7381/KolektorSDD2-Defect-Segmentation-ResNet34-UNet.git
```

```bash
cd KolektorSDD2-Defect-Segmentation-ResNet34-UNet
```

### Create a virtual environment

```bash
python -m venv unet_env
```

### Activate environment (Windows)

```bash
unet_env\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 13. Usage

Run commands from the project root directory.

### Prepare Dataset

```bash
python prepare_dataset.py
```

### Train Model

```bash
python train.py
```

### Evaluate Model

```bash
python evaluate.py
```

### Predict on Images

```bash
python predict.py
```

The scripts use configured dataset paths and parameters. Update path settings if your dataset is stored in a different location.

---

## 14. Limitations

- Defect pixels are highly imbalanced against background.
- Very small or low-contrast defects may be missed.
- Recall is lower than precision, indicating missed defects.
- Performance may vary with lighting, surface texture, and image acquisition conditions.
- Fixed probability thresholding may not be optimal.
- Evaluation on one dataset does not guarantee generalization to other industrial products.
- Real-time performance and deployment on production hardware have not yet been validated.

---

## 15. Future Improvements

- Improve defect recall through loss weighting and sampling.
- Experiment with focal loss and Tversky loss.
- Optimize threshold selection using validation data.
- Add image augmentation.
- Evaluate alternative encoder architectures.
- Experiment with higher input resolution.
- Analyze false positives and false negatives.
- Add confidence-based visualization.
- Optimize inference latency.
- Explore real-time camera integration and production deployment.

---

## 16. Applications

This segmentation pipeline can be adapted for:

- Automated surface inspection.
- Manufacturing quality control.
- Crack and scratch detection.
- Material defect localization.
- Metal surface inspection.
- Automated production-line monitoring.
- Non-destructive visual inspection.

---

## 17. References

- **KolektorSDD2 Dataset:** https://www.vicos.si/resources/kolektorsdd2/
- **U-Net:** https://arxiv.org/abs/1505.04597
- **ResNet:** https://arxiv.org/abs/1512.03385
- **PyTorch:** https://pytorch.org/

### Dataset License

KolektorSDD2 is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0) license. Review the license before using the dataset or derived materials commercially.

---

## Author

**Manjeet Sahu**

Computer Vision | Deep Learning | Machine Learning | Industrial AI

GitHub: https://github.com/manjeet7381

---

*Developed as an applied computer vision project for learning, experimentation, and portfolio demonstration in industrial defect segmentation.*
