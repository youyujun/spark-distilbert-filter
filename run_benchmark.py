import os, subprocess, json
from pathlib import Path

root = Path(".")
out = root / "run_20261216"
env = os.environ.copy()
env["SPARK_LOCAL_IP"] = "127.0.0.1"
env["PYSPARK_PYTHON"] = str(root / ".venv/bin/python")
env["OMP_NUM_THREADS"] = "4"
env["OPENBLAS_NUM_THREADS"] = "4"
cores = sorted(os.sched_getaffinity(0))[:4]
records = []
for n in [1, 2, 4, 8]:
    for rep in range(5):
        for engine in ["pandas", "spark"] if rep % 2 == 0 else ["spark", "pandas"]:
            cmd = [
                "taskset",
                "-c",
                ",".join(map(str, cores)),
                str(root / ".venv/bin/python"),
                str(root / "benchmark_worker.py"),
                engine,
                str(n),
            ]
            p = subprocess.run(
                cmd, cwd=root, env=env, text=True, capture_output=True, check=True
            )
            row = json.loads(p.stdout.strip().splitlines()[-1])
            row["repeat"] = rep
            row["cores"] = cores
            records.append(row)
            (out / "benchmark.json").write_text(json.dumps(records, indent=2))
            print(json.dumps(row), flush=True)
        pair = records[-2:]
        assert all(
            pair[0][k] == pair[1][k]
            for k in ["rows", "score_sum", "characters", "bytes"]
        ), "Output aggregates differ"
