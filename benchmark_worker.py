import sys, json, time, os
from pathlib import Path

start = time.perf_counter()
engine = sys.argv[1]
n = int(sys.argv[2])
base = Path("./data")
paths = [str(base / f"train-{i:05d}-of-00008.parquet") for i in range(n)]
if engine == "pandas":
    import pyarrow.parquet as pq

    count = score_sum = chars = 0
    for path in paths:
        for b in pq.ParquetFile(path).iter_batches(
            batch_size=2048, columns=["text", "score"]
        ):
            d = b.to_pandas()
            count += len(d)
            score_sum += int(d.score.fillna(0).sum())
            chars += int(d.text.fillna("").str.len().sum())
else:
    from pyspark.sql import SparkSession, functions as F

    s = (
        SparkSession.builder.master("local[4]")
        .appName("corpus-benchmark")
        .config("spark.local.dir", "./spark-tmp")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    d = s.read.parquet(*paths)
    row = d.agg(
        F.count("*"),
        F.sum(F.coalesce(F.col("score"), F.lit(0))),
        F.sum(F.length(F.coalesce(F.col("text"), F.lit("")))),
    ).first()
    count, score_sum, chars = map(int, row)
    s.stop()
print(
    json.dumps(
        {
            "engine": engine,
            "files": n,
            "seconds": time.perf_counter() - start,
            "rows": count,
            "score_sum": score_sum,
            "characters": chars,
            "bytes": sum(os.path.getsize(x) for x in paths),
        }
    ),
    flush=True,
)
