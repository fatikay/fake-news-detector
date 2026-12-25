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

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

fake_path = DATA_DIR / "Fake.csv"
true_path = DATA_DIR / "True.csv"
if not fake_path.exists() or not true_path.exists():
    raise FileNotFoundError("Place Fake.csv and True.csv inside the data/ folder.")

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

fake_df["label"] = 0  # Fake
true_df["label"] = 1  # Real

df = pd.concat([fake_df, true_df], ignore_index=True)
df["combined"] = df["title"].fillna("") + " " + df["text"].fillna("")
df["clean_text"] = df["combined"].apply(clean_text)

# Drop empty or duplicate texts BEFORE splitting to avoid train/test leakage
df = df[df["clean_text"].str.len() > 20]
df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

models = {
    "logreg": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "linear_svm": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", CalibratedClassifierCV(LinearSVC(random_state=42), cv=3)),
    ]),
}

metrics = {"dataset_rows_after_dedup": int(len(df)), "test_rows": int(len(X_test)), "models": {}}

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
    print(f"  -> {metrics['models'][name]}")

(MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("Done! Saved models and metrics to models/.")