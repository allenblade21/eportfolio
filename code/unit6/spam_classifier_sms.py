"""
Unit 6: a spam classifier with Scikit-learn

Adapted from the module's sample spam_classifier.py. The sample trains a
Naive Bayes model on five hand-written emails and tests it on one. This
version keeps the same pipeline (CountVectorizer + MultinomialNB) but:

  1. trains on a public dataset, the UCI SMS Spam Collection (5,574 messages)
  2. holds back 20% of the data as a test set the model never sees in training
  3. reports accuracy, precision, recall and F1, not a single prediction
  4. compares the model with two baselines: always answering "not spam",
     and the keyword rule from the sample emailClassifier.js
  5. cross-validates the result and saves a confusion matrix chart

Run:    python spam_classifier_sms.py SMSSpamCollection.tsv
Needs:  Python 3.9+, scikit-learn, pandas, matplotlib
Data:   Almeida and Hidalgo (2011), https://doi.org/10.24432/C5CC84 (CC BY 4.0)
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEED = 42  # fixed so that the split, and therefore the results, can be repeated


# ---------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------

def load_data(path):
    """The file has no header: a label (ham or spam), a tab, then the message."""
    data = pd.read_csv(path, sep="\t", header=None, names=["label", "message"],
                       quoting=3, encoding="utf-8")
    data["spam"] = (data["label"] == "spam").astype(int)  # 1 = spam, 0 = not spam
    return data


# ---------------------------------------------------------------
# 2. The model and the two baselines
# ---------------------------------------------------------------

def build_model():
    """The same pipeline as the sample: word counts, then Naive Bayes."""
    return Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB()),
    ])


def majority_baseline(messages):
    """Always answer 'not spam', the most common class."""
    return [0 for _ in messages]


SPAM_KEYWORDS = ["win", "free", "cash", "selected", "prize"]


def keyword_baseline(messages):
    """The rule from the sample emailClassifier.js, rewritten in Python:
    a message is spam if it contains any of five fixed keywords."""
    return [int(any(word in text.lower() for word in SPAM_KEYWORDS))
            for text in messages]


# ---------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------

def score(name, truth, predicted):
    return {
        "model": name,
        "accuracy": accuracy_score(truth, predicted),
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted, zero_division=0),
        "f1": f1_score(truth, predicted, zero_division=0),
    }


def plot_confusion(matrix, path):
    labels = ["Not spam", "Spam"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Naive Bayes on the test set (1,115 messages)", loc="left", fontsize=11)
    for row in range(2):
        for col in range(2):
            value = matrix[row, col]
            ax.text(col, row, f"{value:,}", ha="center", va="center", fontsize=16,
                    color="white" if value > matrix.max() / 2 else "#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main(path):
    data = load_data(path)
    print(f"Messages: {len(data):,}  spam: {data['spam'].sum():,} "
          f"({data['spam'].mean():.1%})  not spam: {(1 - data['spam']).sum():,}\n")

    # Stratified split: the test set keeps the same share of spam as the whole.
    x_train, x_test, y_train, y_test = train_test_split(
        data["message"], data["spam"], test_size=0.2, stratify=data["spam"],
        random_state=SEED)

    model = build_model()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)

    results = pd.DataFrame([
        score("Always 'not spam'", y_test, majority_baseline(x_test)),
        score("Keyword rule (sample .js)", y_test, keyword_baseline(x_test)),
        score("Naive Bayes (this script)", y_test, predicted),
    ]).set_index("model")
    print(f"Test set: {len(x_test):,} messages\n")
    print(results.round(3).to_string(), "\n")

    matrix = confusion_matrix(y_test, predicted)
    tn, fp, fn, tp = matrix.ravel()
    print(f"Confusion matrix: {tn} true negatives, {fp} false positives, "
          f"{fn} false negatives, {tp} true positives\n")
    plot_confusion(matrix, "confusion_matrix.png")

    # Cross-validation: repeat the experiment on five different splits.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = cross_validate(build_model(), data["message"], data["spam"], cv=folds,
                        scoring=["accuracy", "precision", "recall", "f1"])
    print("5-fold cross-validation (mean, standard deviation):")
    for metric in ["accuracy", "precision", "recall", "f1"]:
        values = cv[f"test_{metric}"]
        print(f"  {metric:<10} {values.mean():.3f}  {values.std():.3f}")

    # The messages the model got wrong are the most useful thing to read.
    wrong = pd.DataFrame({"message": x_test, "actual": y_test, "predicted": predicted})
    wrong = wrong[wrong["actual"] != wrong["predicted"]]
    print("\nSpam the model missed (false negatives), first 5:")
    for text in wrong[wrong["actual"] == 1]["message"].head(5):
        print("  -", text[:100])
    print("\nReal messages flagged as spam (false positives):")
    for text in wrong[wrong["actual"] == 0]["message"]:
        print("  -", text[:100])

    # The same test message as the sample script.
    sample = ["Hello, can we talk tomorrow?"]
    print("\nSample message:", "Spam" if model.predict(sample)[0] == 1 else "Not Spam")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "SMSSpamCollection.tsv")
