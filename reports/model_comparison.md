
# SMS Spam Classifier - Model Experiments

## Dataset
- Original messages: 5,572
- Messages after duplicate removal: 5,169
- Training samples: 4,135
- Testing samples: 1,034

## Experiment 1: Multinomial Naive Bayes

| Configuration | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| TF-IDF + alpha=1.0 | 96.71% | 1.00 | 0.74 | 0.85 |
| TF-IDF + Bigrams, alpha=1.0 | 95.36% | 1.00 | 0.63 | 0.78 |
| TF-IDF + alpha=0.3 | 97.78% | 0.99 | 0.83 | 0.90 |
| TF-IDF + alpha=0.1 | 98.07% | 0.96 | 0.89 | 0.92 |

## Best Configuration

- Algorithm: Multinomial Naive Bayes
- Vectorization: TF-IDF
- N-gram range: (1, 1)
- Alpha: 0.1
- Accuracy: 98.07%
- Spam Precision: 0.96
- Spam Recall: 0.89
- Spam F1-score: 0.92

## Conclusion

Reducing the alpha smoothing parameter from 1.0
to 0.1 improved spam recall and F1-score on the
current test split.

Adding bigrams increased the feature count but
reduced model performance.

The alpha=0.1 configuration performed best in
these experiments.

Note: These experiments reused the same test split.
Cross-validation and a separate final test set are
needed for an unbiased final performance estimate.


## 5-Fold Cross-Validation

Configuration:
- Algorithm: Multinomial Naive Bayes
- Alpha: 0.1
- Vectorization: TF-IDF
- Folds: 5
- Stratification: Enabled

| Metric | Average | Standard Deviation |
|---|---:|---:|
| Accuracy | 98.32% | 0.27% |
| Precision | 97.18% | 0.81% |
| Recall | 89.28% | 2.33% |
| F1-score | 93.04% | 1.19% |

The model demonstrated consistent performance across
the five validation folds.


## Final Evaluation

### Development Set Cross-Validation

5-fold stratified cross-validation on the
development dataset (80% of the data).

| Metric | Average | Standard Deviation |
|---|---:|---:|
| Accuracy | 98.38% | 0.30% |
| Precision | 97.53% | 1.24% |
| Recall | 89.46% | 2.79% |
| F1-score | 93.29% | 1.33% |

### Held-Out Test Set

| Metric | Score |
|---|---:|
| Accuracy | 98.07% |
| Spam Precision | 96% |
| Spam Recall | 89% |
| Spam F1-score | 0.92 |

Test samples: 1,034

Confusion Matrix:

[[898, 5],
 [15, 116]]

### Evaluation Limitation

Earlier hyperparameter experiments used the same
random 80/20 split. Therefore, the held-out test
results should not be considered a fully independent
final benchmark.
