import os, subprocess, time, json
from pathlib import Path
import psutil

root = Path(".")
out = root / "run_20261216_followup"
env = os.environ.copy()
env.update(
    SPARK_LOCAL_IP="127.0.0.1",
    PYSPARK_PYTHON=str(root / ".venv/bin/python"),
    OMP_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="4",
)
cores = sorted(os.sched_getaffinity(0))[:4]
summary = {}
for engine in ["pandas", "spark"]:
    cmd = [
        "taskset",
        "-c",
        ",".join(map(str, cores)),
        str(root / ".venv/bin/python"),
        str(root / "warm_benchmark_worker.py"),
        engine,
    ]
    with (out / f"warm_{engine}.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        peak = 0
        samples = 0
        while proc.poll() is None:
            try:
                p = psutil.Process(proc.pid)
                processes = [p] + p.children(recursive=True)
                rss = 0
                for item in processes:
                    try:
                        rss += item.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                peak = max(peak, rss)
                samples += 1
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.1)
        if proc.returncode:
            raise RuntimeError(f"{engine} failed with {proc.returncode}")
    summary[engine] = {
        "peak_process_tree_rss_bytes": peak,
        "sampling_interval_s": 0.1,
        "samples": samples,
        "cores": cores,
    }
    (out / "warm_memory.json").write_text(json.dumps(summary, indent=2))
for i in range(6):
    p = json.loads((out / "warm_pandas.json").read_text())[i]
    s = json.loads((out / "warm_spark.json").read_text())[i]
    assert all(p[k] == s[k] for k in ["rows", "score_sum", "characters"])
print(json.dumps(summary, indent=2))
