"""Train the Flipkart review sentiment model and save model + report figures."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import clean_text

DATA = Path("data/flipkart_data.csv")
MODEL_PATH = Path("models/sentiment_model.joblib")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)
MODEL_PATH.parent.mkdir(exist_ok=True)

# 1. Load + label (rating >= 4 -> positive, else negative)
df = pd.read_csv(DATA)
df["clean"] = df["review"].map(clean_text)
df["sentiment"] = (df["rating"] >= 4).astype(int)

# 2. Drop duplicate reviews so the same text is not in both train and test
before = len(df)
df = df.drop_duplicates(subset="clean").reset_index(drop=True)
print(f"Rows: {before} -> {len(df)} after removing duplicate reviews")
counts = df["sentiment"].value_counts().sort_index()
print("Class counts (0=negative, 1=positive):", counts.to_dict())

# 3. Class distribution plot (labels follow the index, so they are never swapped)
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Negative", "Positive"], [counts[0], counts[1]], color=["#d9534f", "#5cb85c"])
ax.set_title("Sentiment distribution")
ax.set_ylabel("Number of reviews")
fig.tight_layout()
fig.savefig(REPORTS / "sentiment_distribution.png", dpi=150)
plt.close(fig)

# 4. Split (stratified because the classes are imbalanced)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["sentiment"], test_size=0.2, random_state=42,
    stratify=df["sentiment"])

# 5. TF-IDF + Logistic Regression in a single pipeline
#    (vectorizer is fit on the training split only -> no leakage)
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
pipeline.fit(X_train, y_train)

# 6. Evaluate
pred = pipeline.predict(X_test)
majority = max(y_test.mean(), 1 - y_test.mean())
metrics = {
    "accuracy": round(accuracy_score(y_test, pred), 3),
    "macro_f1": round(f1_score(y_test, pred, average="macro"), 3),
    "negative_f1": round(f1_score(y_test, pred, pos_label=0), 3),
    "positive_f1": round(f1_score(y_test, pred, pos_label=1), 3),
    "majority_class_baseline": round(majority, 3),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
}
print(json.dumps(metrics, indent=2))
print(classification_report(y_test, pred, target_names=["Negative", "Positive"]))
(REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
fig.tight_layout()
fig.savefig(REPORTS / "confusion_matrix.png", dpi=150)
plt.close(fig)

# 7. Most influential words (model coefficients) instead of word clouds
vec, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
words = np.array(vec.get_feature_names_out())
order = np.argsort(clf.coef_[0])
top_neg, top_pos = words[order[:15]], words[order[-15:]]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].barh(top_neg, clf.coef_[0][order[:15]], color="#d9534f")
axes[0].set_title("Words pushing towards Negative")
axes[1].barh(top_pos, clf.coef_[0][order[-15:]], color="#5cb85c")
axes[1].set_title("Words pushing towards Positive")
fig.tight_layout()
fig.savefig(REPORTS / "top_words.png", dpi=150)
plt.close(fig)

# 8. Save
joblib.dump(pipeline, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")
