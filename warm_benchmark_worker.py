import sys, time, json
from pathlib import Path

root = Path(".")
out = root / "run_20261216_followup"
engine = sys.argv[1]
paths = [str(root / "data" / f"train-{i:05d}-of-00008.parquet") for i in range(8)]
records = []
if engine == "pandas":
    import pyarrow.parquet as pq

    def work():
        count = score = chars = 0
        for path in paths:
            for b in pq.ParquetFile(path).iter_batches(
                batch_size=2048, columns=["text", "score"]
            ):
                d = b.to_pandas()
                count += len(d)
                score += int(d.score.fillna(0).sum())
                chars += int(d.text.fillna("").str.len().sum())
        return [count, score, chars]
else:
    from pyspark.sql import SparkSession, functions as F

    s = (
        SparkSession.builder.master("local[4]")
        .appName("corpus-warm-benchmark")
        .config("spark.local.dir", str(root / "spark-tmp"))
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")

    def work():
        d = s.read.parquet(*paths)
        row = d.agg(
            F.count("*"),
            F.sum(F.coalesce(F.col("score"), F.lit(0))),
            F.sum(F.length(F.coalesce(F.col("text"), F.lit("")))),
        ).first()
        return [int(x) for x in row]


for i in range(6):
    t = time.perf_counter()
    values = work()
    seconds = time.perf_counter() - t
    records.append(
        {
            "iteration": i,
            "warmup": i == 0,
            "seconds": seconds,
            "rows": values[0],
            "score_sum": values[1],
            "characters": values[2],
        }
    )
    print(json.dumps(records[-1]), flush=True)
    (out / f"warm_{engine}.json").write_text(json.dumps(records, indent=2))
if engine == "spark":
    s.stop()
