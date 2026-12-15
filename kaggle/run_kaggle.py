"""Runs one training job on a Kaggle GPU notebook (pushed with `kaggle kernels push -p kaggle`).

It installs the two pinned libraries Kaggle lacks, downloads LEVIR-CD (MD5-checked), then
runs src/train.py and src/evaluate.py exactly as on a laptop. Results land in /kaggle/working,
which Kaggle keeps as the notebook's output. Edit RUN before each push.
"""
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# Runs so far: early/model_a, siamese/model_b, siamese + --shift-aug/model_b_shiftaug.
RUN = {"model": "siamese", "run_name": "model_b_shiftaug", "extra_args": ["--shift-aug"]}

# Same pinned files and checksums that torchgeo's LEVIR-CD downloader uses.
BASE_URL = ("https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/"
            "6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6/")
MD5 = {"train": "a638e71f480628652dea78d8544307e4",
       "val": "f7b857978524f9aa8c3bf7f94e3047a4",
       "test": "07d5dd89e46f5c1359e2eca746989ed9"}
DATA = Path("/tmp/levir")       # scratch space: not saved as notebook output
WORK = Path("/kaggle/working")  # saved as notebook output


def run(*cmd: str) -> None:
    """Run a command, streaming its output into the notebook log; stop on failure."""
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def md5sum(path: Path) -> str:
    """MD5 of a file, read in 1 MB chunks."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_levir() -> None:
    """Download and unpack each split into DATA/<split>/{A,B,label}."""
    for split, expected in MD5.items():
        zip_path = DATA / f"{split}.zip"
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE_URL + f"{split}.zip", zip_path)
        assert md5sum(zip_path) == expected, f"{split}.zip checksum mismatch"
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA / split)
        zip_path.unlink()
        print(f"{split}: ok", flush=True)


def main() -> None:
    """Install, download, train, evaluate."""
    run(sys.executable, "-m", "pip", "install", "-q",
        "segmentation-models-pytorch==0.3.4", "albumentations==1.4.21")
    download_levir()
    src = next(Path("/kaggle/input").rglob("train.py")).parent  # our private code dataset
    common = ["--data-root", str(DATA), "--checkpoint-dir", str(WORK / "checkpoints")]
    (WORK / "results").mkdir(exist_ok=True)
    run(sys.executable, str(src / "train.py"), "--model", RUN["model"], "--run-name", RUN["run_name"],
        *RUN.get("extra_args", []), *common, "--results-dir", str(WORK / "results"))
    run(sys.executable, str(src / "evaluate.py"), "--run-name", RUN["run_name"],
        *common, "--results-dir", str(WORK / "results"))


if __name__ == "__main__":
    main()
