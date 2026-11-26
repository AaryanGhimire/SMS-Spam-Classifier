# SMS Spam Classifier

A machine learning project that classifies SMS messages as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP), TF-IDF feature extraction, and Multinomial Naive Bayes.

## Project Overview

This project builds a text classification model to identify unwanted or fraudulent SMS messages. It uses the SMS Spam Collection dataset and compares different model configurations to select the best-performing approach.

## Features

- SMS text preprocessing
- TF-IDF feature extraction
- Multinomial Naive Bayes classification
- Hyperparameter experimentation
- Model evaluation using precision, recall, F1-score, and accuracy
- 5-fold stratified cross-validation
- Interactive command-line spam prediction
- Prediction probability estimates

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib

## Project Structure

```text
SMS-Spam-Classifier/
├── data/
│   └── SMSSpamCollection
├── models/
│   ├── spam_classifier.pkl
│   └── tfidf_vectorizer.pkl
├── notebooks/
├── reports/
│   ├── confusion_matrix.png
│   └── model_comparison.md
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── cross_validate.py
│   └── final_evaluation.py
├── .gitignore
└── README.md
```

## Model Performance

The selected configuration uses:

- **Feature extraction:** TF-IDF (unigrams)
- **Classifier:** Multinomial Naive Bayes
- **Smoothing parameter:** Alpha = 0.1

### Final evaluation results

| Metric | Ham | Spam |
|---|---:|---:|
| Precision | 0.98 | 0.96 |
| Recall | 0.99 | 0.89 |
| F1-score | 0.99 | 0.92 |

**Overall test-split accuracy: 98.07%**

Confusion matrix:

```text
                 Predicted
                 Ham   Spam
Actual Ham       898     5
Actual Spam       15   116
```

The model correctly identified 116 spam messages and missed 15 spam messages in the evaluation split.

### Cross-validation

5-fold cross-validation on the development data:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 98.38% | 0.30% |
| Precision | 97.53% | 1.24% |
| Recall | 89.46% | 2.79% |
| F1-score | 93.29% | 1.33% |

**Evaluation note:** The test split was also used during earlier model experiments and hyperparameter comparisons. Therefore, it should not be considered a completely untouched independent benchmark. A fresh holdout dataset would provide a stronger final assessment.

## Run Locally

### 1. Clone the repository

```bash
git clone git@github.com:AaryanGhimire/SMS-Spam-Classifier.git
cd SMS-Spam-Classifier
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 4. Run the spam detector

```bash
python src/predict.py
```

Enter an SMS message when prompted. Type `exit` to stop the program.

## Example

```text
SMS SPAM DETECTOR
-----------------

Enter an SMS (or type 'exit'):
URGENT! You have won a free iPhone. Claim your prize now!

RESULT: SPAM

Enter an SMS (or type 'exit'):
Hey, are you coming to college tomorrow?

RESULT: HAM (LEGITIMATE)
```

## Dataset

The project uses the **SMS Spam Collection** dataset, containing SMS messages labelled as spam or ham.

Original dataset: [UCI Machine Learning Repository – SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## Future Improvements

- Test on a completely independent dataset
- Build a web-based prediction interface
- Experiment with additional classification algorithms
- Improve detection of previously unseen spam patterns
- Explore deployment as an API

## Author

**Aaryan Ghimire**

GitHub: [AaryanGhimire](https://github.com/AaryanGhimire)