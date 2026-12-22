# ECG Intelligence

### Interactive ECG Heartbeat Classification and Explainability Platform

<p align="center">
  <strong>An academic machine-learning prototype for ECG heartbeat analysis</strong><br>
  Python · Streamlit · scikit-learn · PyWavelets · XGBoost
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20|%203.11-blue" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-App-red" alt="Streamlit">
  <img src="https://img.shields.io/badge/Best%20Model-XGBoost-green" alt="XGBoost">
  <img src="https://img.shields.io/badge/Accuracy-95.30%25-brightgreen" alt="Accuracy">
  <img src="https://img.shields.io/badge/Macro%20F1-82.76%25-yellowgreen" alt="Macro F1">
  <img src="https://img.shields.io/badge/Status-Academic%20Prototype-orange" alt="Status">
</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Objectives](#2-project-objectives)
3. [Dataset](#3-dataset)
4. [System Workflow](#4-system-workflow)
5. [Signal Preprocessing and Feature Engineering](#5-signal-preprocessing-and-feature-engineering)
6. [Machine-Learning Models](#6-machine-learning-models)
7. [Model Evaluation](#7-model-evaluation)
8. [Application Features](#8-application-features)
9. [Technology Stack](#9-technology-stack)
10. [Repository Structure](#10-repository-structure)
11. [Installation and Local Execution](#11-installation-and-local-execution)
12. [Deployment](#12-deployment)
13. [Testing and Verification](#13-testing-and-verification)
14. [Limitations and Ethical Considerations](#14-limitations-and-ethical-considerations)
15. [Future Improvements](#15-future-improvements)
16. [Project Links](#16-project-links)

---

## 1. Project Overview

**ECG Intelligence** is an interactive web application developed to explore the classification of electrocardiogram (ECG) heartbeats using machine-learning techniques. The application uses the MIT-BIH ECG Heartbeat Categorization dataset and provides a workflow for preparing ECG signals, extracting informative features, training classifiers, evaluating their performance, and inspecting individual predictions.

The application is intended for academic learning and experimentation. **It is not a medical device and must not be used to diagnose a patient, guide treatment, or replace a qualified healthcare professional.**

**Live application:** `ADD_YOUR_STREAMLIT_APP_URL_HERE`  
**Source code:** https://github.com/aliaamoabdelradi225-afk/ECG-Intelligence

## 2. Project Objectives

- Build an interactive application for ECG heartbeat classification.
- Apply signal preprocessing techniques to reduce baseline drift and noise.
- Extract time-domain, frequency-domain, and wavelet-based features.
- Implement and compare multiple machine-learning classifiers.
- Evaluate models using class-sensitive metrics, not accuracy alone.
- Provide visual explanations and a downloadable case-specific PDF report.
- Deploy the application so it can be accessed through a web browser.

## 3. Dataset

The application expects two CSV files in the `data/` directory:

| File               | Purpose                             |
| ------------------ | ----------------------------------- |
| `mitbih_train.csv` | Training and validation source data |
| `mitbih_test.csv`  | Held-out test data                  |

Each row contains **187 signal samples followed by one class label**, for a total of 188 columns. The five target categories represented in the application are:

| Label | Heartbeat category                        |
| ----: | ----------------------------------------- |
|     0 | Normal (N)                                |
|     1 | Supraventricular premature (S)            |
|     2 | Premature ventricular contraction (V)     |
|     3 | Fusion of ventricular and normal beat (F) |
|     4 | Unclassifiable beat (Q)                   |

The original dataset files are large and are tracked in the repository using Git LFS. The application reads the files from the `data/` directory.

> **Input format:** A digital inference CSV must contain 187 numeric values per heartbeat and must not include a target-label column. A file containing multiple beats may contain multiple rows; the user can select the row to analyze.

### 3.1 Class distribution

The dataset is **strongly imbalanced**: normal beats (class 0) make up the large majority of rows, while fusion (F) and supraventricular (S) beats are rare. This is the main reason why accuracy alone is misleading and why **Macro F1** is reported alongside it.

![Class distribution of the MIT-BIH training and test files](docs/assets/class_distribution.png)

| Class                    | Training rows | Training share |  Test rows | Test share |
| ------------------------ | ------------: | -------------: | ---------: | ---------: |
| 0 — Normal (N)           |        72,471 |          82.8% |     18,118 |      82.8% |
| 1 — Supraventricular (S) |         2,223 |           2.5% |        556 |       2.5% |
| 2 — Ventricular (V)      |         5,788 |           6.6% |      1,448 |       6.6% |
| 3 — Fusion (F)           |           641 |           0.7% |        162 |       0.7% |
| 4 — Unclassifiable (Q)   |         6,431 |           7.3% |      1,608 |       7.3% |
| **Total**                |    **87,554** |           100% | **21,892** |       100% |

## 4. System Workflow

The following diagram summarizes the main processing stages.

![ECG Intelligence system workflow](docs/assets/system_workflow.png)

1. **Input:** The user provides a digital ECG heartbeat CSV or an ECG image.
2. **Preprocessing:** The signal is cleaned, smoothed, and normalized.
3. **Feature extraction:** Wavelet, FFT-band, and statistical features are calculated.
4. **Machine-learning pipeline:** Features are filtered, scaled, reduced, and passed to the selected classifier.
5. **Evaluation:** The application displays model metrics and classification results.
6. **Explainability:** The application provides case-level feature comparisons and occlusion-based importance.

## 5. Signal Preprocessing and Feature Engineering

### 5.1 Signal preprocessing

The implemented preprocessing sequence includes:

- Baseline correction using the signal endpoints.
- Fourth-order Butterworth low-pass filtering with a 40 Hz cutoff (the code's configured sampling frequency is 125 Hz).
- Savitzky–Golay smoothing.
- Min–max normalization.
- Handling of the valid signal length for zero-padded beats.

### 5.2 Feature extraction

The application combines several feature families:

- **Wavelet features:** Discrete Wavelet Transform using `db4` at level 4, with summary statistics and energy calculated from the coefficients.
- **Frequency-domain features:** FFT magnitude and energy across six frequency bands.
- **Statistical and morphological features:** Mean, standard deviation, skewness, kurtosis, peak position, and valid signal length.
- **Signal samples:** The cleaned 187-point heartbeat is also included in the feature representation.

### 5.3 Feature preparation

The model pipeline includes variance filtering, standardization, and PCA configured to retain 99% of the variance. These transformations are fitted on training data rather than the held-out test data.

When `imbalanced-learn` is available, class balancing is applied to the training portion only. If it is unavailable, the application continues without that optional balancing step.

![Feature engineering pipeline](docs/assets/feature_pipeline.png)

## 6. Machine-Learning Models

The application provides eight selectable classifiers:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Multi-Layer Perceptron (MLP — scikit-learn)
5. K-Nearest Neighbors (KNN)
6. Support Vector Machine (SVM with RBF kernel)
7. Gaussian Naive Bayes
8. XGBoost

The user selects a classifier and configures its available parameters in the application. The selected model is trained when the training action is triggered. A new training run is required after changing model parameters.

## 7. Model Evaluation

The models were evaluated on the project's held-out test set. The following results are the recorded results from the project experiments.

| Rank | Classifier           | Accuracy | Macro F1 |
| ---: | -------------------- | -------: | -------: |
|    1 | XGBoost              |   95.30% |   82.76% |
|    2 | Random Forest        |   95.27% |   82.00% |
|    3 | MLP (scikit-learn)   |   95.19% |   81.47% |
|    4 | SVM (RBF)            |   89.05% |   68.68% |
|    5 | Decision Tree        |   85.39% |   62.76% |
|    6 | KNN                  |   84.05% |   64.00% |
|    7 | Logistic Regression  |   71.18% |   50.65% |
|    8 | Gaussian Naive Bayes |   58.14% |   38.63% |

![Comparison of model test metrics](docs/assets/model_performance.png)

### 7.1 Accuracy vs. Macro F1

Every model scores noticeably lower on Macro F1 than on accuracy. The gap is caused by the class imbalance shown in Section 3.1: a model can reach high accuracy by predicting the dominant normal class well, while performing poorly on the rare classes. Macro F1 gives each class equal weight, so it exposes this weakness.

![Gap between accuracy and macro F1 for each classifier](docs/assets/accuracy_f1_gap.png)

The three best models (XGBoost, Random Forest, MLP) keep a gap of roughly 13 percentage points, while simpler models such as Logistic Regression and Naive Bayes show both lower scores overall and a wider gap.

### 7.2 Evaluation metrics

- **Accuracy:** Overall proportion of correctly classified test examples.
- **Macro Precision:** Precision calculated independently for each class and then averaged equally.
- **Macro Recall:** Recall calculated independently for each class and then averaged equally.
- **Macro F1-score:** Harmonic mean of precision and recall for each class, averaged equally.
- **Confusion Matrix:** Displays correct and incorrect predictions for each class.
- **Classification Report:** Provides per-class precision, recall, F1-score, and support.

Macro-averaged metrics are particularly relevant when class frequencies differ, because each class contributes equally to the macro average.

**Interpretation:** XGBoost achieved the highest recorded accuracy (95.30%) and Macro F1-score (82.76%) among the tested models. These are experimental results on this dataset and do not establish clinical performance or generalization to real-world patients.

## 8. Application Features

### 8.1 Model configuration and training

- Select one of the eight supported classifiers.
- Adjust the model parameters exposed in the interface.
- Train the selected model and display its evaluation results.

### 8.2 Digital ECG input

- Upload a CSV containing one or more heartbeat rows.
- Select a heartbeat row when multiple rows are provided.
- Process the selected 187-sample signal and request a prediction.

### 8.3 ECG image input

- Upload an image containing an ECG trace.
- Crop/select a single heartbeat and adjust extraction settings.
- Inspect the extracted waveform before running the prediction.

**Image-input limitation:** Digitizing a plotted ECG image is an approximate pixel-to-signal operation. It cannot recover the original measured electrical signal or guarantee its calibration. The digital CSV route is preferable when the original signal is available.

### 8.4 Explainability and visualization

- Compare selected case features with reference normal beats.
- Display occlusion-based importance to show how portions of the input affect the model output.
- Visualize relevant signal and model-evaluation results.

These explanations describe model behavior; they are not clinical interpretations of cardiac physiology.

### 8.5 PDF report

The application can generate a case-specific PDF report containing the prediction and relevant analysis outputs. The report includes a notice that the software is an academic prototype, not a medical device.

<!--
### 8.6 Application screenshots
Add your own screenshots from the running app to docs/assets/ and uncomment this block:

![Model training page](docs/assets/screenshot_training.png)
![Prediction page](docs/assets/screenshot_prediction.png)
![Explainability page](docs/assets/screenshot_explainability.png)
-->

## 9. Technology Stack

| Technology       | Role                                       |
| ---------------- | ------------------------------------------ |
| Python           | Main programming language                  |
| Streamlit        | Interactive web application                |
| NumPy and Pandas | Numerical operations and data handling     |
| SciPy            | Signal filtering and statistical functions |
| PyWavelets       | Wavelet decomposition                      |
| scikit-learn     | Preprocessing, classifiers, and evaluation |
| XGBoost          | Gradient-boosted classifier                |
| Matplotlib       | Plots and visualizations                   |
| Pillow (PIL)     | ECG image handling                         |
| Joblib           | Model serialization                        |
| ReportLab        | PDF report generation                      |

## 10. Repository Structure

```text
ECG-Intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .gitattributes
├── .gitignore
├── data/
│   ├── mitbih_train.csv
│   └── mitbih_test.csv
└── docs/
    └── assets/
        ├── system_workflow.png
        ├── feature_pipeline.png
        ├── model_performance.png
        ├── class_distribution.png
        └── accuracy_f1_gap.png
```

The `.venv/`, Python cache files, and locally saved trained models are excluded from version control. Dataset CSV files are stored through Git LFS.

## 11. Installation and Local Execution

### Requirements

- Python 3.10 or 3.11 (recommended for the project environment).
- Git (optional, for cloning the repository).
- The two dataset CSV files in `data/`.

### Steps on Windows

```bash
git clone https://github.com/aliaamoabdelradi225-afk/ECG-Intelligence.git
cd ECG-Intelligence

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

If Git LFS is installed, make sure the dataset files are pulled successfully after cloning:

```bash
git lfs install
git lfs pull
```

Then open the local Streamlit URL displayed in the terminal (usually `http://localhost:8501`).

## 12. Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the project's GitHub repository.

**Live application:** `ADD_YOUR_STREAMLIT_APP_URL_HERE`

The deployment uses:

- Repository: `aliaamoabdelradi225-afk/ECG-Intelligence`
- Branch: `main`
- Main application file: `app.py`

Access to the deployed application depends on the sharing/privacy settings configured in Streamlit Community Cloud.

## 13. Testing and Verification

The following application workflows were tested by the project team:

- Opening the deployed application successfully.
- Selecting a model and running the training/evaluation workflow.
- Uploading an ECG input and running the analysis workflow.
- Viewing the prediction and associated visual outputs.
- Generating and downloading the PDF report.

The reported model metrics are experimental results from the held-out dataset. They should be interpreted in the context of the dataset and implementation rather than as clinical validation.

## 14. Limitations and Ethical Considerations

- The project is an academic prototype, not a certified medical device.
- The dataset-based results do not guarantee performance on signals from other devices, hospitals, or patient populations.
- ECG image digitization is approximate and may introduce extraction errors.
- Model explanations indicate which input features or signal regions influenced the model; they do not prove a physiological cause.
- The application must not be used for diagnosis, treatment decisions, or emergency medical decisions.
- The held-out test set should not be repeatedly used for parameter tuning; validation results should guide model selection.
- The dataset is heavily imbalanced, so rare classes (S and F) are the hardest to classify and results on them should be read with extra caution.

## 15. Future Improvements

Potential future work includes:

- Testing on independent ECG datasets and external patient cohorts.
- Improving image calibration and signal digitization.
- Adding patient-level validation strategies where patient identifiers are available.
- Expanding model interpretability and class-specific error analysis.
- Improving accessibility, interface guidance, and report customization.

## 16. Project Links

- **GitHub repository:** https://github.com/aliaamoabdelradi225-afk/ECG-Intelligence
- **Live Streamlit app:** https://ecg-intelligence-9ttfeqytkq82vrkjeupve3.streamlit.app/

---

<p align="center">
  <strong>ECG Intelligence</strong><br>
  Academic Machine-Learning Project
</p>
