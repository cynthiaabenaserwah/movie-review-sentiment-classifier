# Movie Review Sentiment Classifier

## Overview
This project builds a model that classifies movie reviews as positive or negative. It compares two models, Logistic Regression and Multinomial Naive Bayes.

## Dataset
IMDB Dataset of 50K Movie Reviews, from Kaggle. It has 50,000 reviews in two columns (`review` and `sentiment`), with 25,000 positive and 25,000 negative. The file is too large for GitHub, so download it from Kaggle and place it in the same folder as the notebook.

## Method
1. Text cleaning: lowercase, remove HTML tags and punctuation, remove stop words. The words "not", "no" and "nor" were kept because they change the meaning of a review.
2. Split: 80% training and 20% testing.
3. Features: TF-IDF with up to 20,000 terms (single words and word pairs).
4. Models: Logistic Regression and Multinomial Naive Bayes.

## Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.905 | 0.900 | 0.912 | 0.906 |
| Multinomial Naive Bayes | 0.880 | 0.869 | 0.896 | 0.882 |

The final model is Logistic Regression because it scored higher on all four measures.

On the 10,000 test reviews, it got 4,491 of 5,000 negative reviews right and 4,561 of 5,000 positive reviews right. Precision and recall are 0.90 to 0.91 for both classes.

![Confusion matrix](confusion_matrix.png)

## Sample Predictions
```
This movie was amazing, I loved every minute of it. -> Positive (0.95)
Terrible film. The plot made no sense and I was bored. -> Negative (0.99)
It was not good at all. -> Negative (0.94)
A decent movie, but a bit too long. -> Positive (0.65)
This movie was boring and way too long. -> Negative (0.95)
```
The number in brackets is the model's confidence. The mixed review has the lowest confidence.

## Files
- `movie_review_sentiment_classifier.ipynb`: training, evaluation and prediction code
- `sentiment_model.joblib`: the trained model
- `tfidf_vectorizer.joblib`: the saved TF-IDF vectorizer
- `confusion_matrix.png`: the confusion matrix

## How to Run
1. Download the dataset from Kaggle and place `IMDB Dataset.csv` in the same folder as the notebook.
2. Open the notebook in Jupyter or Google Colab.
3. Run all cells.
4. To use the saved model, load both `.joblib` files with `joblib.load()`.

## Tools
Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn
