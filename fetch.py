from pathlib import Path
import hashlib
from huggingface_hub import hf_hub_download

for line in Path("inputs.sha256").read_text().splitlines():
    digest, path = line.split()
    data = path.startswith("data/")
    if not Path(path).exists():
        hf_hub_download(
            repo_id="HuggingFaceFW/fineweb-edu-llama3-annotations"
            if data
            else "distilbert/distilbert-base-uncased",
            repo_type="dataset" if data else "model",
            revision="72df4c92fb1b48beceb16016e8f695ec40a6c3a5"
            if data
            else "12040accade4e8a0f71eabdb258fecc2e7e948be",
            filename=path if data else Path(path).name,
            local_dir="." if data else "model/distilbert",
        )
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(path)
    print("OK", path)
if len(list(Path("data").glob("train-*.parquet"))) != 8:
    raise ValueError("Unexpected shard count")
