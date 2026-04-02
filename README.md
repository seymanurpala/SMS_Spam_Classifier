# Spam / Ham Classifier

A text classification project that detects whether an SMS message is spam or ham (legitimate) using Naive Bayes and Bag-of-Words vectorization.

## Dataset

- Source: `spam.csv`
- Columns used: `label` (ham / spam), `mesaj` (message text)
- Target: `label_num` — ham → 0, spam → 1

## Pipeline

- Label encoding: ham → 0, spam → 1
- Text cleaning: lowercase conversion, special character removal, whitespace normalization
- Vectorization: CountVectorizer (Bag-of-Words)
- Train / test split: 80% train, 20% test

## Model

Multinomial Naive Bayes trained on CountVectorizer output with 5-fold cross-validation.

## Evaluation

- Accuracy
- Confusion Matrix
- 5-Fold Cross-Validation score

## Prediction

The model accepts a raw message input at runtime and returns SPAM or HAM as output.

## Usage

```bash
jupyter notebook Spam_Ham_Classifier.ipynb
```

## Requirements

- Python 3.x
- scikit-learn, pandas, numpy, matplotlib, seaborn

