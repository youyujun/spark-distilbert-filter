from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

root = Path("./run_20261216")
df = pd.read_parquet(root / "prepared.parquet")
frames = {}
for part in ("train", "validation", "test"):
    keys = pd.read_csv(root / (part + "_sample.csv"), usecols=["hash"])
    frames[part] = keys.merge(df, on="hash", how="left", validate="one_to_one")
cols = ["log_length", "line_length", "unique_words", "digit_ratio", "line_unique"]
output = []
for cutoff in [3, 2]:
    for removed in [None] + cols:
        chosen = [c for c in cols if c != removed]
        model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        )
        train, test = frames["train"], frames["test"]
        model.fit(train[chosen], train.score >= cutoff)
        pred = model.predict_proba(test[chosen])[:, 1]
        output.append(
            {
                "cutoff": cutoff,
                "removed": removed,
                "average_precision": float(
                    average_precision_score(test.score >= cutoff, pred)
                ),
            }
        )
(root / "ablation.json").write_text(json.dumps(output, indent=2))
print(json.dumps(output, indent=2))
