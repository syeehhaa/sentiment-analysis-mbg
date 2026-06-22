# Sentiment Analysis — YouTube Comments on Indonesia's MBG Program

Sentiment analysis of public opinion toward Indonesia's *Makan Bergizi Gratis* (Free Nutritious Meal) program, based on YouTube comments, using SVM + TF-IDF.

## Overview

This research analyzes public sentiment toward the MBG government program by classifying YouTube comments into three sentiment classes: **positive**, **neutral**, **negative**.

- **Method:** Support Vector Machine (SVM) + TF-IDF feature weighting
- **Data source:** YouTube comments (collected via YouTube Data API)
- **Labeling:** Manual annotation (3-class + `irrelevant` for off-topic comments)

## Research questions

1. How does the public express sentiment toward the MBG program on YouTube?
2. How can SVM + TF-IDF be used to perform sentiment analysis on public opinion about MBG?
3. How accurate is the SVM model in classifying public sentiment on MBG?

## Methodology

1. **Data collection** — crawling YouTube comments via YouTube Data API
2. **Manual labeling** — positive / neutral / negative / irrelevant
3. **Preprocessing** — cleaning, case folding, tokenizing, normalization, filtering (stopword removal), stemming, label encoding
4. **Data splitting** — hold-out / percentage split across 4 scenarios:
   - 60/40, 70/30, 80/20, 90/10 (train/test)
5. **Feature extraction** — TF-IDF
6. **Model training** — SVM classifier
7. **Evaluation** — confusion matrix, accuracy, precision, recall, F1-score

## Tech stack

- Python — NumPy, Pandas, Matplotlib, Seaborn
- Scikit-learn, NLTK, Sastrawi (Indonesian stemmer), cleantext
- Google Colaboratory

## Repository structure

```
.
├── notebooks/      # Jupyter notebooks for crawling, preprocessing, training
├── src/            # Reusable scripts
├── reports/        # Full proposal / write-up (PDF)
└── data/           # Raw and labeled comment data
```

## Authors

Nabila Muthia Putri, Ibtihal Qomariyyah Luthfiyyah, Syaikha Amirah Zikrina — Faculty of Computer Science, Universitas Indonesia
