# ECG-Based Cardiac Arrhythmia Detection

## About This Project

I developed this project as part of my undergraduate thesis in Biomedical Engineering.
My interest in biomedical signal processing and the application of machine learning to disease detection led me to explore how traditional signal processing and classical machine learning algorithms can contribute to cardiac arrhythmia detection using ECG signals.
Rather than focusing on achieving the highest possible accuracy, I wanted to understand how feature extraction, class imbalance, model selection, and evaluation methods influence classification performance.

## Dataset

For this study, I used the MIT-BIH Arrhythmia Database, available through PhysioNet.
The dataset contains 48 ECG recordings with a sampling frequency of 360 Hz.
After feature extraction, the final dataset consisted of:

- 109,398 heartbeat samples
- 74,984 normal beats
- 34,414 arrhythmic beats

Dataset: https://physionet.org/content/mitdb/1.0.0/

## What I Did

The project involved several stages:
1. ECG signal preprocessing and QRS detection using the Pan–Tompkins algorithm.
2. Extraction of 11 temporal, statistical, and morphological ECG features.
3. Binary classification of normal and arrhythmic heartbeats.
4. Comparison of four classical machine learning algorithms.
5. Investigation of the effect of SMOTE on classification performance.
6. Record-wise train-test splitting and five-fold cross-validation.
7. Feature importance and permutation importance analysis.
8. Statistical analysis using IBM SPSS.

## Machine Learning Models

I implemented and compared four models:
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)

Each model was evaluated using accuracy, sensitivity, specificity, precision, and F1-score.

## ECG Features

The following 11 features were extracted for classification:
| Category | Features |
|---|---|
| Temporal | Pre-RR, Post-RR, RR Ratio |
| Statistical | Mean, Standard Deviation, Minimum, Maximum |
| Amplitude and Energy | Peak-to-Peak, Energy, RMS |
| Morphological | QRS Width |

## Main Findings

The Pan–Tompkins algorithm achieved an overall sensitivity of 87.25%, precision of 88.96%, and an F1-score of 88.09% in QRS detection.
Among the four machine learning models, Random Forest showed the best overall classification performance before applying SMOTE.

| Metric | Random Forest |
|---|---:|
| Accuracy | 78.60% |
| Sensitivity | 78.58% |
| Specificity | 78.60% |
| Precision | 40.47% |
| F1-Score | 53.43% |

One of the important aspects of this project was understanding why accuracy alone is not sufficient when evaluating medical classification models, particularly when working with imbalanced datasets.

## Tools and Libraries

- Python
- NumPy
- Pandas
- SciPy
- WFDB
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- IBM SPSS Statistics

## Future Directions

I would like to further explore more advanced signal processing techniques, and deep learning approaches.

## About Me

Zahra Zarafshani
My research interests include biomedical signal processing, machine learning, stimulating, medical data analysis, and computational approaches to disease detection and prevention.

## Note
This repository is based on my undergraduate research.

This project is intended for research and educational purposes, not clinical diagnosis.
