"""Fit the published TS2Vec encoder on the original patient-disjoint heartbeat gallery."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from experiments.vldb.era_joint_search_20261117.paths import ARCHIVE_ROOT
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/vldb/published_consumers_20261125"
DATA = ARCHIVE_ROOT / "data/prepared"
UPSTREAM = "https://github.com/yuezhihan/ts2vec"
COMMIT = "b0088e14a99706c05451316dc6db8d3da9351163"
SEED = 20261125


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_upstream(checkout):
    if not checkout.exists():
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--quiet", UPSTREAM, str(checkout)],
                       check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", COMMIT], check=True)
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError(f"Expected TS2Vec {COMMIT}, found {head} at {checkout}")
    files = ("ts2vec.py", "utils.py", "models/__init__.py", "models/encoder.py",
             "models/dilated_conv.py", "models/losses.py")
    for name in files:
        blob = subprocess.check_output(["git", "-C", str(checkout), "show", f"HEAD:{name}"])
        if (checkout/name).read_bytes() != blob:
            raise ValueError(f"Modified TS2Vec source {name}")
    sys.path.insert(0, str(checkout))
    from ts2vec import TS2Vec
    from utils import init_dl_program
    return TS2Vec, init_dl_program


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--upstream", type=Path,
                        default=Path(tempfile.gettempdir()) / "jointzip-ts2vec-b0088e1")
    parser.add_argument("--output", type=Path, default=OUT)
    return parser.parse_args()


def create_encoder(config, callback=None):
    cls, init = load_upstream(config.upstream)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = init("cuda:0", seed=SEED, deterministic=True, max_threads=1)
    return cls(input_dims=1, output_dims=320, hidden_dims=64, depth=10, device=device, lr=.001,
               batch_size=8, max_train_length=3000, after_iter_callback=callback)


def main():
    config = arguments()
    config.output.mkdir(parents=True, exist_ok=True)
    values = config.data/"MITBIH_train_values.npy"
    train = np.load(values, allow_pickle=False)[:, :, None]
    assert train.shape == (1536,256,1) and np.isfinite(train).all()
    started = time.monotonic()
    def progress(model, loss):
        if model.n_iters % 50 == 0:
            print(f"{model.n_iters} updates in {time.monotonic()-started:.1f} s, loss {loss:.8f}",
                  flush=True)
    encoder = create_encoder(config, progress)
    metadata = dict(encoder="TS2Vec, Yue et al., AAAI 2022", doi="10.1609/aaai.v36i8.20881",
                    repo=UPSTREAM, git_commit=COMMIT, trained_input=values.name,
                    input_sha256=sha(values), inputs=1536, length=256, channels=1, seed=SEED,
                    batch_size=8, output_dims=320, hidden_dims=64, depth=10, lr=.001,
                    max_train_length=3000, training_updates="author default 600 (1536*256 > 100000)",
                    representation="author full_series max pooling + Euclidean retrieval over original gallery",
                    data_use="unlabeled original TRAIN only; one fixed seed; same checkpoint for all archives",
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                    numpy=np.__version__, deterministic_cudnn=True, tf32=False)
    record = config.output/"ts2vec_training.json"
    record.write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    losses = encoder.fit(train, verbose=True)
    assert encoder.n_iters == 600 and np.isfinite(losses).all()
    checkpoint = config.output/"ts2vec_encoder.pkl"
    temporary = checkpoint.with_suffix(".partial")
    encoder.save(str(temporary))
    temporary.replace(checkpoint)
    metadata.update(checkpoint_sha256=sha(checkpoint), actual_updates=encoder.n_iters,
                    complete_epochs=encoder.n_epochs, complete_epoch_mean_losses=losses,
                    training_seconds=time.monotonic()-started)
    record.write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
