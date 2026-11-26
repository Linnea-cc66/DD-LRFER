# DD-LRFER

**PyTorch implementation of the method described in:**

> **Dual-Teacher Guided Learning Method with Degradation-aware Facial Relation Modeling for Low-resolution Facial Expression Recognition**  
> Linjia He, Yuanlun Xie, Yue Yu, Xiaoshuai Hao, and Yijun Lu

This repository contains the implementation of a dual-teacher-guided learning framework with **degradation-aware facial relation modeling** for low-resolution facial expression recognition (LRFER).

## Overview

Low-resolution facial images lose fine-grained expression cues, but some spatial relationships between facial regions remain informative. The proposed method combines complementary supervision from two high-resolution (HR) teachers with region-aware information extracted from the low-resolution (LR) input:

- **HR FER teacher:** A ResNet-18 network providing task-specific, expression-discriminative knowledge through logit-based knowledge distillation (**KD**).
- **CLIP teacher:** A CLIP ViT-B/32 model adapted to facial expression recognition using **LoRA**. Its visual branch provides HR image embeddings for semantic supervision. Category-level text prototypes are constructed using the original pretrained CLIP text encoder.
- **LR student:** A ResNet-18 backbone that learns from degraded facial images and integrates **degradation-aware facial relation modeling**. The student is initialized using ResNet-18 weights pretrained on MS-Celeb-1M.

The two teacher networks are **frozen during student training**. **Only the student network, including its relation-modeling branch, is used at inference time.**

<!-- The framework figure is referenced as framework.png in the manuscript.
     Add the actual image to this repository before inserting a Markdown image link. -->

## Method

### 1. CLIP-Guided Semantic Distillation (CGSD)

**CGSD** transfers complementary semantic information through two objectives:

- **Text Prototype Alignment Loss (TPAL):** Aligns normalized student embeddings with expression-category text prototypes. The paper uses **four textual descriptions per expression category** to construct each prototype.
- **Cross-Resolution Instance Contrastive Loss (CRICL):** Enforces bidirectional, instance-level correspondence between LR student embeddings and their paired HR CLIP image embeddings.

The semantic objective is

$$
\mathcal{L}_{\mathrm{CGSD}} = \mathcal{L}_{\mathrm{TPAL}} + \mathcal{L}_{\mathrm{CRICL}}.
$$

### 2. Degradation-Aware Facial Relation Modeling

The student includes two cooperating components:

- **Degradation Sensitivity Estimation Module (DSEM):** Uses the **native LR image** and a version subjected to an additional bilinear downsampling–upsampling operation. It estimates region-specific degradation sensitivity by comparing the extra-degradation response with local image variation.
- **Degradation-Aware Relation Modeling (DARM):** Divides the feature map from the **third ResNet-18 residual stage** into **Upper (U), Middle (M), and Lower (L)** regions. It computes ordered pairwise feature differences, **U–M**, **M–L**, and **U–L**, and modulates them using the regional sensitivity scores from DSEM.

For a pair of regions \((r,t)\), the modulation weight is the **mean of their degradation sensitivity scores**:

$$
w_{rt}=\frac{q_r+q_t}{2}, \qquad
\widetilde{\Delta}_{rt}=w_{rt}\Delta_{rt}.
$$

The original and modulated differences are concatenated, normalized, and mapped to relation logits. The relation logits are **added to the student's global classification logits**. The relation classifier is zero-initialized, as described in the paper.

### 3. Training Objective

Student training combines label-smoothed classification loss, HR FER teacher knowledge distillation, and CGSD:

$$
\mathcal{L}_{\mathrm{total}}
=\lambda_1\mathcal{L}_{\mathrm{CLS}}
+\lambda_2\mathcal{L}_{\mathrm{KD}}
+\lambda_3\mathcal{L}_{\mathrm{CGSD}}.
$$

The FER teacher provides temperature-scaled logit distillation; the CLIP teacher provides category-level text semantics and cross-resolution instance guidance. All three objectives optimize the student jointly.

## Datasets and Resolution Settings

The paper reports experiments on the following datasets, using their specified training and testing splits:

| Dataset | Training images | Testing images | Expression categories |
| --- | ---: | ---: | ---: |
| RAF-DB | 12,271 | 3,068 | 7 |
| FERPlus | 25,045 | 3,137 | 8 |
| CAER-S | 49,007 | 20,992 | 7 |

For FERPlus, the paper adopts **majority voting** for the expression labels and **excludes the validation subset**.

The same synthetic LR generation procedure is used for all three datasets:

1. Resize each source image to **100 × 100** using bicubic interpolation.
2. Apply bilinear downsampling at a scale of **×2**, **×4**, or **×8**, yielding **50 × 50**, **25 × 25**, or **12 × 12** pixels, respectively.
3. Bilinearly resize the degraded image to **224 × 224** for the student backbone. Retain the native degraded image for DSEM.

During training, random horizontal flipping is applied with probability **0.5**. Images are normalized to **[-1, 1]**. The testing pipeline uses no random augmentation.

**Dataset availability:** Dataset images are not provided in the uploaded source code; obtain them from the respective dataset owners under their applicable terms.

## Implementation Details

The following settings are specified in the manuscript:

| Setting | Value |
| --- | --- |
| Student backbone | ResNet-18 |
| Student initialization | MS-Celeb-1M pretrained ResNet-18 weights |
| FER teacher | Dataset-specific pretrained ResNet-18 |
| CLIP teacher | ViT-B/32, adapted with LoRA before student training |
| Optimizer | Adam |
| Initial learning rate | 0.0005 |
| Training epochs | 80 |
| Learning-rate schedule | Cosine annealing |
| Batch size | 64 |
| Label smoothing | 0.1 |
| FER KD temperature | 4.0 |
| FER KD weight ($\lambda_2$) | 1.0 |
| Semantic temperature | 0.07 |
| CGSD weight ($\lambda_3$) | 0.7 |
| Maximum gradient clipping norm | 5.0 |
| Default random seed | 42 |
| Experimental hardware reported in the paper | NVIDIA L40 GPU (46 GB), Linux |

The two teachers remain fixed while the student and its trainable components are optimized.

## Results Reported in the Manuscript

**Recognition accuracy (%), random seed 42.** These values are transcribed from the manuscript's comparison with the ResNet-18 baseline.

| Dataset | Method | ×2 | ×4 | ×8 |
| --- | --- | ---: | ---: | ---: |
| RAF-DB | ResNet-18 baseline | 88.005 | 84.322 | 74.316 |
| RAF-DB | **DD-LRFER** | **89.798** | **85.887** | **76.369** |
| FERPlus | ResNet-18 baseline | 87.217 | 84.763 | 72.490 |
| FERPlus | **DD-LRFER** | **88.142** | **86.484** | **73.988** |
| CAER-S | ResNet-18 baseline | 88.700 | 86.471 | 83.065 |
| CAER-S | **DD-LRFER** | **89.896** | **88.605** | **86.214** |

### Stability Across Random Seeds

The manuscript also reports five-run results using seeds **42, 0, 1, 2, and 3**:

| Dataset | ×2 (mean ± std) | ×4 (mean ± std) | ×8 (mean ± std) |
| --- | ---: | ---: | ---: |
| RAF-DB | 89.563 ± 0.265 | 85.711 ± 0.149 | 75.926 ± 0.275 |
| FERPlus | 88.346 ± 0.282 | 86.350 ± 0.201 | 73.777 ± 0.253 |
| CAER-S | 89.897 ± 0.160 | 88.683 ± 0.218 | 86.478 ± 0.326 |

### Component Ablation on RAF-DB

**Recognition accuracy (%), as reported in the manuscript.** “FER KD” denotes FER teacher supervision; “CLIP KD” denotes CLIP semantic supervision.

| Setting | FER KD | CLIP KD | DARM | ×2 | ×4 | ×8 |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| A0 | No | No | No | 88.005 | 84.322 | 74.316 |
| A1 | Yes | No | No | 88.625 | 84.778 | 74.707 |
| A2 | No | Yes | No | 89.016 | 85.495 | 75.978 |
| A3 | No | No | Yes | 88.559 | 84.094 | 74.544 |
| A4 | Yes | Yes | No | 89.439 | 85.658 | 75.717 |
| A5 | Yes | No | Yes | 88.364 | 84.420 | 74.348 |
| A6 | No | Yes | Yes | 89.374 | 85.528 | 76.043 |
| **A7 (full method)** | **Yes** | **Yes** | **Yes** | **89.798** | **85.887** | **76.369** |

The complete configuration (A7) achieves the highest accuracy among the eight ablation settings at all three scales. The manuscript additionally compares degradation-sensitivity weighting strategies and representative FER methods.

**Important:** These are **results reported in the manuscript**, not results automatically reproduced by running the files in this repository.

## Code Structure

```text
DD-LRFER/
├── data_input.py    # Image loading, augmentation, and dataset utilities
├── model.py         # ResNet-18 student and degradation-aware relation branch
├── train.py         # Student training with frozen FER and CLIP teachers
├── test.py          # Student-only evaluation and CSV prediction export
├── fur.py           # Standalone accuracy utility for two-column prediction files
└── README.md
```

## Running the Currently Provided Code

> **Implementation scope:** The five provided Python files are currently configured for **RAF-DB with seven expression classes**. Although the manuscript reports FERPlus and CAER-S results, the current files should **not** be described as directly runnable on those datasets without the relevant dataset- and class-specific adjustments (in particular, FERPlus uses eight classes in the manuscript).

### Dependencies

The provided Python files import `torch`, `torchvision`, `numpy`, `Pillow`, `transformers`, and `peft`. Install mutually compatible versions for your Python/CUDA environment. **The manuscript does not specify exact package versions.**

### RAF-DB Directory Layout

`data_input.py` and `train.py` expect an `ImageFolder`-style dataset:

```text
/path/to/rafdb/
├── train/
│   ├── Anger/
│   ├── Disgust/
│   ├── Fear/
│   ├── Happiness/
│   ├── Neutral/
│   ├── Sadness/
│   └── Surprise/
└── test/
    ├── Anger/
    ├── Disgust/
    ├── Fear/
    ├── Happiness/
    ├── Neutral/
    ├── Sadness/
    └── Surprise/
```

### Model Assets

The supplied training implementation requires assets prepared separately:

| Asset | Role |
| --- | --- |
| MS-Celeb-1M pretrained ResNet-18 checkpoint | Initializes the student backbone |
| Pretrained RAF-DB FER teacher checkpoint | Supplies HR classification logits |
| Local CLIP ViT-B/32 model | Base CLIP teacher |
| FER-adapted CLIP LoRA adapter | Adapted CLIP vision model used for student supervision |
| Stored CLIP text prototypes and metadata | Category-level semantic guidance |

The CLIP adapter directory is expected by the code to contain `adapter_model.safetensors`, `adapter_config.json`, `evidence_text_features.pt`, and `teacher_metadata.json`. The code also expects `model.safetensors` in the local CLIP model directory. The uploaded files do **not** include these weights or provide verified download links.

### Training

Before running `train.py`, configure the path and scale variables defined near the top of that file:

```python
# Values to configure in train.py
gpu_id = 0                   # Select an available CUDA device index
SCALE = 4                    # Choose 2, 4, or 8
OUTPUT_DIR = "/path/to/output/rafdb_x4"
DATA_DIR = "/path/to/rafdb/"
STUDENT_INIT_CHECKPOINT = "/path/to/resnet18_msceleb.pth"
TEACHER_CHECKPOINT = "/path/to/fer_teacher.pth"
CLIP_MODEL = "/path/to/clip-vit-base-patch32"
CLIP_ADAPTER = "/path/to/clip_lora_adapter"
```

Then run:

```bash
python train.py
```

Use a different output directory for each downsampling scale. The training script saves `best_model.pth`, training metrics, and configuration files.

### Evaluation

For a trained student checkpoint, run:

```bash
python test.py \
  --scale 4 \
  --checkpoint /path/to/output/rafdb_x4/best_model.pth \
  --data-dir /path/to/rafdb \
  --student-init-checkpoint /path/to/resnet18_msceleb.pth \
  --output /path/to/output/rafdb_x4/predictions.csv
```

`test.py` reports classification accuracy and saves a CSV containing `sample_index`, `prediction`, and `label`. Evaluation loads the **student only**, not either teacher. The current model constructor still expects its initialization checkpoint when constructing the student.

**Evaluation-protocol disclosure:** The provided `train.py` evaluates on the folder named `test` after each epoch and selects `best_model.pth` based on that accuracy. Therefore, this checkpoint selection uses the test split rather than a separate validation split. This behavior is documented here so users can interpret reproduction results appropriately.

## Citation

The manuscript title and author list are shown at the top of this README. **Publication venue, DOI, and final BibTeX entry are not provided in the uploaded manuscript**, so no published citation is asserted here. Please use the finalized bibliographic information when available.

## Acknowledgements

The manuscript acknowledges support from the **Sichuan Science and Technology Program (No. 2025ZNSFSC1483)**.

## License

See a `LICENSE` file if one is added to this repository. Third-party datasets, pretrained weights, and model assets remain subject to their own usage and redistribution terms.
