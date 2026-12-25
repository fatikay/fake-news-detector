import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from utils import clean_text

DATA_PATH = Path("data/nigerian_news.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, encoding="cp1252")

# Map text labels to numbers (0 = fake, 1 = real) to match Track 1
df["label_num"] = df["label"].astype(str).str.strip().str.lower().map({"fake": 0, "real": 1})
df = df.dropna(subset=["headline", "label_num"])

# Clean headlines using the same utils.py helper
df["clean_text"] = df["headline"].astype(str).apply(clean_text)
df = df[df["clean_text"].str.len() > 0]
df = df.drop_duplicates(subset=["clean_text"])

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label_num"].astype(int),
    test_size=0.2,
    random_state=42,
    stratify=df["label_num"].astype(int),
)

models = {
    "ng_logreg": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000)),
    ]),
    "ng_linear_svm": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", CalibratedClassifierCV(LinearSVC())),
    ]),
}

metrics = {
    "dataset_rows_after_dedup": int(len(df)),
    "models": {},
}

for name, pipeline in models.items():
    print(f"Training {name}...")
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics["models"][name] = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
    }

    joblib.dump(pipeline, MODELS_DIR / f"{name}_pipeline.joblib", compress=3)
    print(f" -> {metrics['models'][name]}")

(MODELS_DIR / "ng_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("Done! Saved Nigerian models and metrics to models/.")