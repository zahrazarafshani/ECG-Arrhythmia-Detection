# Experimental Results

This section presents the main results of my undergraduate research on ECG-based arrhythmia detection using traditional signal processing and machine learning methods.

## 1. QRS Detection

The Pan–Tompkins algorithm achieved the following results:

| Metric | Result |
|---|---:|
| Sensitivity | 87.25% |
| Precision | 88.96% |
| F1-Score | 88.09% |

## 2. Machine Learning Classification

Four machine learning algorithms were evaluated: Decision Tree, Support Vector Machine, Random Forest, and K-Nearest Neighbors.

Random Forest showed a relatively balanced performance across the evaluated metrics.

### Random Forest — Without SMOTE

| Metric | Result |
|---|---:|
| Accuracy | 78.60% |
| Sensitivity | 78.58% |
| Specificity | 78.60% |
| Precision | 40.47% |
| F1-Score | 53.43% |

## 3. Five-Fold Cross-Validation

Record-wise cross-validation was performed to evaluate model stability across different data partitions.

### Random Forest

| Metric | Mean ± SD |
|---|---:|
| Accuracy | 75.36 ± 4.46% |
| Sensitivity | 60.28 ± 11.84% |
| Specificity | 82.39 ± 11.87% |
| Precision | 65.26 ± 15.41% |
| F1-Score | 60.48 ± 2.36% |

## 4. Discussion

The results suggest that traditional ECG features combined with machine learning can be useful for distinguishing between normal and arrhythmic heartbeats under the labeling approach used in this study.

However, the relatively low precision highlights the limitations of the current approach and the need for further improvements.

## 5. Research Note

These results were obtained during my undergraduate thesis research. The reorganized scripts in this repository have not yet been independently verified to reproduce all reported results.

The findings are intended for academic research and should not be interpreted as evidence of clinical readiness.
