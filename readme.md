# ♻️ Waste Category Classifier

A deep-learning image-classification system that identifies the **material type of a waste item** from a photo and then maps it to **Recyclable** or **Non-recyclable**. The model uses **transfer learning with MobileNetV2** in TensorFlow/Keras, handles class imbalance with class weights, and is deployed as an interactive **Gradio** web demo.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Dataset](#dataset)
4. [Tools and Technologies](#tools-and-technologies)
5. [Project Workflow](#project-workflow)
6. [Data Preparation](#data-preparation)
7. [Class Imbalance](#class-imbalance)
8. [Data Augmentation](#data-augmentation)
9. [Model Architecture](#model-architecture)
10. [Training Strategy](#training-strategy)
11. [Recyclability Mapping](#recyclability-mapping)
12. [Evaluation](#evaluation)
13. [Results](#results)
14. [How to Run](#how-to-run)
15. [Web Demo](#web-demo)
16. [Experiments](#experiments)
17. [Limitations](#limitations)
18. [Future Improvements](#future-improvements)
19. [Acknowledgements and License](#acknowledgements-and-license)

---

## Project Overview

```text
Waste photo
     ↓
Resize + augmentation (training only)
     ↓
MobileNetV2 preprocessing
     ↓
Pretrained MobileNetV2 (ImageNet) feature extractor
     ↓
Global average pooling → Dropout → Dense softmax
     ↓
Material class (e.g. Plastic, Glass, Paper)
     ↓
Recyclable / Non-recyclable decision
     ↓
Gradio web demo
```

The project covers the full machine-learning lifecycle: data download, cleaning, de-duplication, splitting, imbalance handling, transfer learning, fine-tuning, evaluation, error analysis, model saving, and deployment.

---

## Problem Statement

Sorting waste correctly reduces recycling contamination, but it is hard for people to do consistently. This project asks:

> Given a photo of a single waste item, can a model predict its material and whether it is typically recyclable?

- **Task type:** Multiclass image classification (9 classes), followed by a rule-based binary decision
- **Input:** RGB image
- **Output:** Material class, confidence, and Recyclable / Non-recyclable label

---

## Dataset

- **Name:** RealWaste
- **Size:** 4,752 images
- **Classes:** 9 waste material types
- **Image type:** Real-world photographs of waste items
- **Sources:**
  - [UCI Machine Learning Repository – RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste)
  - [Kaggle – joebeachcapital/realwaste](https://www.kaggle.com/datasets/joebeachcapital/realwaste)

### Classes

| Class | Example decision |
|---|---|
| Cardboard | Recyclable |
| Food Organics | Non-recyclable |
| Glass | Recyclable |
| Metal | Recyclable |
| Miscellaneous Trash | Non-recyclable |
| Paper | Recyclable |
| Plastic | Recyclable |
| Textile Trash | Non-recyclable |
| Vegetation | Non-recyclable |

> The recyclable/non-recyclable column is an example mapping. Recycling rules differ by city and country, so edit it for your region.

### Dataset downloaded with KaggleHub

```python
import kagglehub
path = kagglehub.dataset_download("joebeachcapital/realwaste")
```

### Data split

All images are pooled, then split with stratification so every class appears in every set.

| Split | Share | Purpose |
|---|---:|---|
| Training | 70% | Update model weights |
| Validation | 15% | Early stopping and model selection |
| Test | 15% | Final evaluation, used once |

| Split | Images |
|---|---:|
| Training | `<add>` |
| Validation | `<add>` |
| Test | `<add>` |

---

## Tools and Technologies

| Category | Tools |
|---|---|
| Language | Python 3 |
| Deep learning | TensorFlow, Keras |
| Pretrained model | MobileNetV2 (ImageNet weights) |
| Data handling | NumPy, Pandas, Pillow |
| Evaluation | scikit-learn |
| Visualization | Matplotlib |
| Data download | KaggleHub |
| Deployment | Gradio |
| Environment | Jupyter Notebook / Google Colab |

---

## Project Workflow

1. Download RealWaste with KaggleHub.
2. Detect class labels from image folder names.
3. Remove corrupted images.
4. Remove exact duplicate files.
5. Inspect class balance.
6. Create a stratified 70/15/15 split.
7. Compute class weights from training labels only.
8. Build `tf.data` input pipelines.
9. Apply augmentation to training images only.
10. Train a new classification head on a frozen MobileNetV2.
11. Fine-tune the top MobileNetV2 layers with a very low learning rate.
12. Evaluate on the test set.
13. Analyze confusion and misclassified images.
14. Convert material predictions into a recyclable decision.
15. Save the model and deploy a Gradio demo.

---

## Data Preparation

| Step | Description |
|---|---|
| Label detection | Class name is taken from each image's parent folder |
| Corrupted-image check | Files that cannot be opened with Pillow are skipped |
| Duplicate removal | Byte-identical images are removed to avoid train/test leakage |
| Resizing | 224 × 224 on GPU, 160 × 160 on CPU |
| Batching | Batch size 32 on GPU, 16 on CPU |
| Preprocessing | MobileNetV2 `preprocess_input` inside the model |
| Prefetching | `tf.data` prefetch overlaps loading with training |

Because preprocessing is part of the saved model, no manual pixel scaling is needed at prediction time.

---

## Class Imbalance

Waste categories rarely have equal numbers of images, and accuracy alone can hide poor performance on small classes.

- Class balance is inspected with a bar chart and the max/min image ratio.
- Class weights are computed using scikit-learn's `balanced` mode on **training labels only**.
- Rarer classes receive larger weights in the loss function.
- **Macro-F1** and per-class recall are used as the main metrics.

| Class | Images | Class weight |
|---|---:|---:|
| `<class>` | `<add>` | `<add>` |

---

## Data Augmentation

Augmentation is applied **only during training**, never to validation or test data.

| Layer | Setting | Why |
|---|---|---|
| `RandomFlip` | Horizontal and vertical | Waste items have no fixed orientation |
| `RandomRotation` | 0.2 | Items appear at any angle |
| `RandomZoom` | 0.2 | Varying distance from the camera |
| `RandomContrast` | 0.2 | Varying lighting conditions |

---

## Model Architecture

| Layer | Details |
|---|---|
| Input | Image, 3 channels |
| Augmentation | Flip, rotation, zoom, contrast |
| Preprocessing | MobileNetV2 `preprocess_input` |
| Base model | MobileNetV2, `include_top=False`, ImageNet weights |
| Pooling | GlobalAveragePooling2D |
| Regularization | Dropout (0.3) |
| Output | Dense(9), softmax |

### Why transfer learning?

- The pretrained network already recognizes edges, textures, and shapes.
- It trains faster and needs fewer images than a CNN built from scratch.
- It often generalizes better on small datasets.

### Loss function

Sparse categorical cross-entropy, because labels are integer class IDs and the output is a 9-way softmax:

\[
L = -\log(p_{\text{correct class}})
\]

---

## Training Strategy

### Stage 1: Feature extraction

| Setting | Value |
|---|---|
| Base model | Frozen (`training=False`) |
| Optimizer | Adam, learning rate 1e-3 |
| Class weights | Enabled |
| Callbacks | EarlyStopping, ModelCheckpoint, ReduceLROnPlateau |

### Stage 2: Fine-tuning

| Setting | Value |
|---|---|
| Base model | Last 40 layers unfrozen |
| Optimizer | Adam, learning rate 1e-5 |
| Class weights | Enabled |
| Recompile | Required after changing `trainable` |

A very small learning rate is used during fine-tuning so pretrained weights are adjusted gently rather than destroyed.

### Overfitting control

- Data augmentation
- Dropout
- Early stopping on validation loss with best-weight restoration
- Learning-rate reduction on plateau
- Separate validation and test sets
- Duplicate removal before splitting

---

## Recyclability Mapping

The classifier predicts the **material**, and a simple rule converts it into a recycling decision.

```python
RECYCLABLE = {"cardboard", "glass", "metal", "paper", "plastic"}
```

Any class not in this set is labeled **Non-recyclable**.

Recyclability depends on local recycling programs, contamination, and item condition. This mapping is a simplified example, not an official guideline.

---

## Evaluation

### Material-level metrics (9 classes)

| Metric | Why it matters |
|---|---|
| Accuracy | Overall share of correct predictions |
| Macro-F1 | Equal weight for every class, important under imbalance |
| Per-class precision, recall, F1 | Shows which materials are hard |
| Confusion matrix | Shows which materials are confused |
| Most-confused pairs | Guides error analysis |

### Recyclable-decision metrics (2 classes)

| Metric | Why it matters |
|---|---|
| Precision, recall, F1 | Quality of the final decision |
| Confusion matrix | Shows false "recyclable" and false "non-recyclable" |
| **False-recyclable count** | Non-recyclable items placed in recycling can contaminate the bin |

### Qualitative analysis

- Visual inspection of misclassified images
- Low-confidence predictions
- Testing on the author's own phone photos

---

## Results

> Fill in these tables with your own measured results. Do not report numbers you did not measure.

### Material-level performance (test set)

| Metric | Value |
|---|---:|
| Test accuracy | `<add>` |
| Macro-F1 | `<add>` |
| Test loss | `<add>` |

### Training stages

| Stage | Validation accuracy | Validation loss |
|---|---:|---:|
| Feature extraction | `<add>` | `<add>` |
| Fine-tuning | `<add>` | `<add>` |

### Per-class results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cardboard | `<add>` | `<add>` | `<add>` | `<add>` |
| Food Organics | `<add>` | `<add>` | `<add>` | `<add>` |
| Glass | `<add>` | `<add>` | `<add>` | `<add>` |
| Metal | `<add>` | `<add>` | `<add>` | `<add>` |
| Miscellaneous Trash | `<add>` | `<add>` | `<add>` | `<add>` |
| Paper | `<add>` | `<add>` | `<add>` | `<add>` |
| Plastic | `<add>` | `<add>` | `<add>` | `<add>` |
| Textile Trash | `<add>` | `<add>` | `<add>` | `<add>` |
| Vegetation | `<add>` | `<add>` | `<add>` | `<add>` |

### Recyclable decision (test set)

| Metric | Recyclable | Non-recyclable |
|---|---:|---:|
| Precision | `<add>` | `<add>` |
| Recall | `<add>` | `<add>` |
| F1-score | `<add>` | `<add>` |

Non-recyclable items wrongly predicted as recyclable: `<add>`

### Visual results

Add your own images here:

- Learning curves (loss and accuracy, with the fine-tuning start marked)
- Material confusion matrix
- Recyclable decision confusion matrix
- Examples of misclassified images
- Screenshot of the Gradio demo

### Error analysis

Summarize your observations, for example:

- Which materials are most often confused (such as glass vs plastic, or paper vs cardboard)
- Whether rare classes have lower recall
- How performance differs on your own phone photos
- Effects of lighting, background, crushed items, or mixed materials

---

## How to Run

### Requirements

```text
tensorflow
kagglehub
scikit-learn
numpy
pandas
matplotlib
pillow
gradio
```

```bash
pip install tensorflow kagglehub scikit-learn numpy pandas matplotlib pillow gradio
```

### Steps

1. Create a Kaggle account and an API token (needed if KaggleHub asks for credentials).
2. Open the notebook in Jupyter or Google Colab. Choose a GPU runtime in Colab for faster training.
3. Run the cells in order:

| Order | Step |
|---|---|
| 1 | Install libraries |
| 2 | Download dataset with KaggleHub |
| 3 | Imports and settings |
| 4 | Detect images and classes |
| 5 | Remove corrupted images and duplicates |
| 6 | Check class balance |
| 7 | Split data and compute class weights |
| 8 | Build data pipelines |
| 9 | Preview data and augmentation |
| 10 | Build model |
| 11 | Stage 1 training |
| 12 | Stage 2 fine-tuning |
| 13 | Learning curves |
| 14 | Test evaluation |
| 15 | Confusion matrix |
| 16 | Recyclable decision evaluation |
| 17 | Misclassified images |
| 18 | Save model |
| 19 | Predict single image |
| 20 | Gradio demo |

> The test set should be used only once, after all tuning is finished.

### Hardware note

The code automatically uses smaller image sizes, batch sizes, and fewer epochs when no GPU is detected. Training on CPU works but is much slower.

---

## Web Demo

The Gradio interface lets a user upload a waste photo and see:

- The predicted material
- The recyclable / non-recyclable decision
- The confidence score
- The top 3 predicted classes
- A low-confidence warning when confidence is below 60%

```python
demo.launch()
```

This opens a local web page. In Colab, `demo.launch(share=True)` creates a temporary public link.

### Predict a single image in code

```python
import json, numpy as np
from PIL import Image
from tensorflow import keras

model = keras.models.load_model("waste_classifier/waste_classifier.keras")
names = json.load(open("waste_classifier/class_names.json"))

img = Image.open("my_photo.jpg").convert("RGB").resize((224, 224))
arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)

probs = model.predict(arr, verbose=0)
print(names[probs.argmax()], f"{probs.max():.1%}")
```

Use the same image size that was used during training. The saved model already includes preprocessing, so do not divide pixel values by 255.

---

## Experiments

| Experiment | Change | What to observe |
|---|---|---|
| 1 | With vs without class weights | Macro-F1 and rare-class recall |
| 2 | Frozen base vs fine-tuning | Gain from fine-tuning |
| 3 | Fine-tune last 20, 40, or 80 layers | Best unfreeze depth |
| 4 | MobileNetV2 vs EfficientNetB0 | Accuracy vs speed |
| 5 | Light vs strong augmentation | Train/validation gap |
| 6 | Confidence threshold 0.5, 0.6, 0.8 | Coverage vs error rate |
| 7 | Own phone photos | Real-world vs benchmark gap |
| 8 | Smaller training subsets | Benefit of transfer learning on little data |

---

## Limitations

- Recyclability depends on local rules, so the mapping is a simplification.
- The model predicts the material of a **single** main item. Photos with several items may be misclassified.
- Dirty, crushed, wet, or mixed-material items (such as plastic-lined paper cups) are hard cases.
- Benchmark photos may differ from everyday photos in lighting and background, so real-world accuracy may be lower.
- Confidence scores are not guaranteed to be perfectly calibrated.
- This is a learning prototype, not a certified waste-sorting system.

---

## Future Improvements

- Compare against EfficientNet, ResNet, or ConvNeXt backbones
- Add Grad-CAM to show which image regions drive predictions
- Add an "unknown / not waste" class
- Calibrate prediction probabilities
- Add object detection for images with multiple items
- Collect and add custom phone photos for fine-tuning
- Add region-specific recycling rules
- Convert to TensorFlow Lite for mobile use
- Host the demo permanently on Hugging Face Spaces

---

## Acknowledgements and License

- Dataset: **RealWaste**, available through the UCI Machine Learning Repository and Kaggle.
- Pretrained weights: MobileNetV2 trained on ImageNet, provided through Keras Applications.
- Frameworks: TensorFlow, Keras, scikit-learn, Matplotlib, Gradio.

Check the dataset's license and citation requirements on its source page, and add your own project license here, for example MIT.
20. [Author](#author)
---

## Author

**<Your Full Name>**
Machine Learning and Data Science Learner

- 💼 LinkedIn: [Najeeb Ahmed](https://www.linkedin.com/in/najeeb-ahmed-346110262/)
- 💻 GitHub: [Najeeb Ahmed](https://github.com/NajeebAhmed69)
- 📧 Email: <najeebahmd69@gmail.com>

If you found this project useful or have suggestions, feel free to connect or open an issue.