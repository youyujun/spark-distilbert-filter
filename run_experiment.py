import json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
)
from xgboost import XGBClassifier
import torch
from transformers import AutoTokenizer, AutoModel

ROOT = Path(".")
OUT = ROOT / "run_20261216"
np.random.seed(42)
torch.manual_seed(42)
df = pd.read_parquet(OUT / "prepared.parquet")
sets = {}
for name, cap in [("train", 20000), ("validation", 5000), ("test", 5000)]:
    part = df[df.split == name].copy()
    part["sample_key"] = part["hash"].map(
        lambda x: hashlib.sha256(("sample42:" + x).encode()).hexdigest()
    )
    sets[name] = part.sort_values("sample_key").head(cap).reset_index(drop=True)
train, val, test = [sets[x] for x in ["train", "validation", "test"]]
features = ["log_length", "line_length", "unique_words", "digit_ratio", "line_unique"]
res = []
preds = test[["hash", "domain", "label", "score", "tokens"]].copy()
times = {}


def evaluate(name, v, t):
    precision, recall, threshold = precision_recall_curve(val.label, v)
    f = (
        2
        * precision[:-1]
        * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    )
    best = np.max(f)
    th = float(np.max(threshold[np.isclose(f, best, rtol=0, atol=1e-12)]))
    pred = t >= th
    row = {
        "model": name,
        "threshold": th,
        "average_precision": average_precision_score(test.label, t),
        "precision": precision_score(test.label, pred, zero_division=0),
        "recall": recall_score(test.label, pred, zero_division=0),
        "f1": f1_score(test.label, pred, zero_division=0),
    }
    res.append(row)
    preds[name] = t
    print(json.dumps(row), flush=True)


start = time.time()
evaluate("line_uniqueness", val.line_unique.to_numpy(), test.line_unique.to_numpy())
times["line_uniqueness"] = time.time() - start
start = time.time()
model = LogisticRegression(max_iter=500, random_state=42)
model.fit(train[features], train.label)
evaluate(
    "structural_lr",
    model.predict_proba(val[features])[:, 1],
    model.predict_proba(test[features])[:, 1],
)
joblib.dump(model, OUT / "structural_lr.joblib")
times["structural_lr"] = time.time() - start
start = time.time()
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=1,
    random_state=42,
    n_jobs=8,
    tree_method="hist",
)
model.fit(train[features], train.label)
evaluate(
    "xgboost",
    model.predict_proba(val[features])[:, 1],
    model.predict_proba(test[features])[:, 1],
)
model.save_model(OUT / "xgboost.json")
times["xgboost"] = time.time() - start
start = time.time()
vec = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_features=100000,
    dtype=np.float32,
    sublinear_tf=True,
)
x = vec.fit_transform(train.text)
model = LogisticRegression(max_iter=300, random_state=42)
model.fit(x, train.label)
evaluate(
    "tfidf_lr",
    model.predict_proba(vec.transform(val.text))[:, 1],
    model.predict_proba(vec.transform(test.text))[:, 1],
)
joblib.dump((vec, model), OUT / "tfidf_lr.joblib")
times["tfidf_lr"] = time.time() - start
start = time.time()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(ROOT / "model/distilbert", local_files_only=True)
encoder = (
    AutoModel.from_pretrained(ROOT / "model/distilbert", local_files_only=True)
    .to(device)
    .eval()
)


def embed(frame):
    out = []
    with torch.inference_mode():
        for start in range(0, len(frame), 32):
            inputs = tok(
                frame.text.iloc[start : start + 32].tolist(),
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            mask = (inputs.pop("special_tokens_mask") == 0) & (
                inputs["attention_mask"] == 1
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            mask = mask.to(device)
            hidden = encoder(**inputs).last_hidden_state
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp(
                min=1
            ).unsqueeze(-1)
            out.append(pooled.cpu().numpy())
            if start % 3200 == 0:
                print("embedding", len(frame), start, flush=True)
    return np.vstack(out)


a, b, c = [embed(x) for x in (train, val, test)]
np.savez_compressed(OUT / "embeddings.npz", train=a, validation=b, test=c)
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(a, train.label)
evaluate("distilbert_lr", model.predict_proba(b)[:, 1], model.predict_proba(c)[:, 1])
joblib.dump(model, OUT / "distilbert_lr.joblib")
times["distilbert_lr"] = time.time() - start
preds.to_parquet(OUT / "test_predictions.parquet", index=False)
for name, frame in sets.items():
    frame[["hash", "domain", "label"]].to_csv(OUT / (name + "_sample.csv"), index=False)
(OUT / "metrics.json").write_text(
    json.dumps(
        {
            "metrics": res,
            "wall_seconds": times,
            "sample_sizes": {k: len(v) for k, v in sets.items()},
            "seed": 42,
            "device": device,
            "model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        },
        indent=2,
    )
)
