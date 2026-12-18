import json, hashlib, re, unicodedata, platform, sys
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tldextract

ROOT = Path(".")
OUT = ROOT / "run_20261216"
OUT.mkdir(exist_ok=True)
ext = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=str(ROOT / "tld_cache"))
rows = []
rejected = {"empty": 0, "score": 0, "domain": 0, "token_count": 0}
for f in sorted((ROOT / "data").glob("train-*.parquet")):
    pf = pq.ParquetFile(f)
    for batch in pf.iter_batches(
        batch_size=2048, columns=["text", "score", "metadata"]
    ):
        for item in batch.to_pylist():
            text = item["text"]
            score = item["score"]
            meta = item["metadata"] or {}
            if not text or not text.strip():
                rejected["empty"] += 1
                continue
            if score not in range(6):
                rejected["score"] += 1
                continue
            try:
                host = urlsplit(meta.get("url") or "").hostname or ""
                part = ext(host)
                domain = part.top_domain_under_public_suffix
            except Exception:
                domain = ""
            if not domain:
                rejected["domain"] += 1
                continue
            tokens = meta.get("token_count")
            if not isinstance(tokens, int) or tokens <= 0:
                rejected["token_count"] += 1
                continue
            norm = " ".join(unicodedata.normalize("NFC", text).split())
            digest = hashlib.sha256(norm.encode()).hexdigest()
            lines = [x.strip() for x in text.splitlines() if x.strip()]
            words = re.findall(r"\b\w+\b", text.lower())
            n = max(len(text), 1)
            features = [
                np.log1p(n),
                np.mean([len(x) for x in lines]) if lines else 0,
                len(set(words)) / max(len(words), 1),
                sum(c.isdigit() for c in text) / n,
                len(set(lines)) / max(len(lines), 1),
            ]
            rows.append((digest, domain, int(score), tokens, text, *features))
df = pd.DataFrame(
    rows,
    columns=[
        "hash",
        "domain",
        "score",
        "tokens",
        "text",
        "log_length",
        "line_length",
        "unique_words",
        "digit_ratio",
        "line_unique",
    ],
)
before = len(df)
sizes = df.groupby("hash")["score"].nunique()
conflict = set(sizes[sizes > 1].index)
df = df[~df["hash"].isin(conflict)].copy()
after_conflict = len(df)
df = (
    df.sort_values(["hash", "domain", "text"], kind="stable")
    .drop_duplicates("hash", keep="first")
    .copy()
)


def split(domain):
    x = int(hashlib.sha256(("42:" + domain).encode()).hexdigest(), 16) % 100
    return "train" if x < 70 else "validation" if x < 85 else "test"


df["split"] = df.domain.map(split)
df["label"] = (df.score >= 3).astype("int8")
df.to_parquet(OUT / "prepared.parquet", index=False)
summary = {
    "input_files": 8,
    "rejected": rejected,
    "valid_before_duplicates": before,
    "conflicting_rows_removed": before - after_conflict,
    "duplicate_rows_removed": after_conflict - len(df),
    "remaining": len(df),
    "splits": df.groupby("split")
    .agg(
        pages=("hash", "size"),
        domains=("domain", "nunique"),
        positives=("label", "sum"),
        tokens=("tokens", "sum"),
    )
    .to_dict("index"),
    "seed": 42,
    "python": sys.version,
    "platform": platform.platform(),
}
(OUT / "data_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
