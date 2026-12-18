import json, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
)

root = Path(".")
old = root / "run_20261216"
out = root / "run_20261216_followup"
out.mkdir(exist_ok=True)
df = pd.read_parquet(
    old / "prepared.parquet", columns=["hash", "text", "label", "domain"]
)
tok = AutoTokenizer.from_pretrained(
    root / "model/distilbert", local_files_only=True, use_fast=True
)
parts = {}
stats = {}
start = time.time()
for name in ["train", "validation", "test"]:
    keys = pd.read_csv(old / (name + "_sample.csv"), usecols=["hash"])
    d = keys.merge(df, on="hash", how="left", validate="one_to_one")
    prefixes = []
    overflow = 0
    for startrow in range(0, len(d), 32):
        text = d.text.iloc[startrow : startrow + 32].tolist()
        batch = tok(
            text,
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=256,
            padding=False,
        )
        first = {}
        counts = {}
        for j, idx in enumerate(batch["overflow_to_sample_mapping"]):
            counts[idx] = counts.get(idx, 0) + 1
            if idx not in first:
                ends = [end for begin, end in batch["offset_mapping"][j] if end > begin]
                first[idx] = max(ends, default=0)
        for i, t in enumerate(text):
            prefixes.append(t[: first[i]])
            overflow += counts[i] > 1
    d["prefix"] = prefixes
    parts[name] = d
    stats[name] = {
        "documents": len(d),
        "truncated": int(overflow),
        "truncation_fraction": float(overflow / len(d)),
    }
    print(name, stats[name], flush=True)
train, val, test = [parts[x] for x in ["train", "validation", "test"]]
vec = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_features=100000,
    dtype=np.float32,
    sublinear_tf=True,
)
x = vec.fit_transform(train.prefix)
model = LogisticRegression(max_iter=300, random_state=42)
model.fit(x, train.label)
v = model.predict_proba(vec.transform(val.prefix))[:, 1]
t = model.predict_proba(vec.transform(test.prefix))[:, 1]
p, r, th = precision_recall_curve(val.label, v)
f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
threshold = float(np.max(th[np.isclose(f, np.max(f), rtol=0, atol=1e-12)]))
label = t >= threshold
pred = pd.read_parquet(old / "test_predictions.parquet")
assert (pred["hash"].to_numpy() == test["hash"].to_numpy()).all()
pred["tfidf_matched_prefix"] = t
pred.to_parquet(out / "matched_predictions.parquet", index=False)
domains, idx = np.unique(pred.domain, return_inverse=True)
groups = [np.flatnonzero(idx == i) for i in range(len(domains))]
rng = np.random.default_rng(42)
diffs = []
for _ in range(1000):
    ids = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    y = pred.label.to_numpy()[ids]
    if len(np.unique(y)) < 2:
        continue
    diffs.append(
        average_precision_score(y, pred.distilbert_lr.to_numpy()[ids])
        - average_precision_score(y, t[ids])
    )
results = {
    "label_cutoff": 3,
    "prefix_limit_positions": 256,
    "seed": 42,
    "truncation": stats,
    "matched_tfidf": {
        "average_precision": average_precision_score(test.label, t),
        "threshold": threshold,
        "precision": precision_score(test.label, label, zero_division=0),
        "recall": recall_score(test.label, label, zero_division=0),
        "f1": f1_score(test.label, label, zero_division=0),
    },
    "distilbert_ap": average_precision_score(test.label, pred.distilbert_lr),
    "paired_ap_difference_interval_95": [
        float(x) for x in np.percentile(diffs, [2.5, 97.5])
    ],
    "bootstrap_draws": len(diffs),
    "elapsed_s": time.time() - start,
}
joblib.dump((vec, model), out / "tfidf_prefix.joblib")
(out / "matched_prefix_results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2), flush=True)
