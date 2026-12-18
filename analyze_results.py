import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

root = Path("./run_20261216")
d = pd.read_parquet(root / "test_predictions.parquet")
models = ["line_uniqueness", "structural_lr", "xgboost", "tfidf_lr", "distilbert_lr"]
rng = np.random.default_rng(42)
domains, ix = np.unique(d.domain, return_inverse=True)
groups = [np.flatnonzero(ix == i) for i in range(len(domains))]
boot = {m: [] for m in models}
diff = []
for _ in range(1000):
    selected = rng.integers(0, len(groups), len(groups))
    ids = np.concatenate([groups[i] for i in selected])
    y = d.label.to_numpy()[ids]
    if len(np.unique(y)) < 2:
        continue
    vals = {m: average_precision_score(y, d[m].to_numpy()[ids]) for m in models}
    for m in models:
        boot[m].append(vals[m])
    diff.append(vals["distilbert_lr"] - vals["tfidf_lr"])
intervals = {
    m: [float(x) for x in np.percentile(v, [2.5, 97.5])] for m, v in boot.items()
}
intervals["distilbert_minus_tfidf"] = [
    float(x) for x in np.percentile(diff, [2.5, 97.5])
]
budgets = []
for m in models:
    q = d.sort_values([m, "hash"], ascending=[False, True], kind="stable")
    cum = q.tokens.cumsum().to_numpy()
    total = int(q.tokens.sum())
    for fraction in [0.1, 0.25, 0.5]:
        budget = int(total * fraction)
        k = int(np.searchsorted(cum, budget, side="right"))
        selected = q.iloc[:k]
        used = int(selected.tokens.sum())
        positive = int((selected.tokens * selected.label).sum())
        budgets.append(
            {
                "model": m,
                "budget_fraction": fraction,
                "pages": k,
                "budget_tokens": budget,
                "used_tokens": used,
                "unused_tokens": budget - used,
                "positive_token_share": positive / used if used else None,
                "domains": int(selected.domain.nunique()),
            }
        )
(root / "analysis.json").write_text(
    json.dumps(
        {
            "domain_bootstrap_draws": len(diff),
            "seed": 42,
            "ap_95_percentile_intervals": intervals,
            "budget_results": budgets,
        },
        indent=2,
    )
)
print(json.dumps({"intervals": intervals, "budget_results": budgets}, indent=2))
