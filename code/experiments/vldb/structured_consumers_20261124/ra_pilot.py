"""Reproduce the BIDMC R+A experiment in WSL with python3 -m experiments.vldb.structured_consumers_20261124.ra_pilot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.vldb.era_joint_search_20261117 import compression, runtime
from . import no_e_pilot, no_e_temporal, temporal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=no_e_pilot.ARCHIVE)
    parser.add_argument("--run", type=Path, default=temporal.OUTPUT / "ra_pilot")
    args = parser.parse_args()
    args.data = args.archive / "data"
    codec, container = runtime.setup()
    dataset = "RespirationExternal"
    policy = ("RA", None, 0.99, 0.02)
    meta = json.loads((args.data / "PREPARATION.json").read_bytes())["datasets"][dataset]
    source = np.load(args.data / meta["splits"]["val"]["values_path"], allow_pickle=False)
    with no_e_pilot.INDEX.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    encodings = []
    for backend in temporal.BACKENDS:
        trials = no_e_pilot.build_trials(args.archive, rows, dataset, backend, source, codec, container)
        encodings.append(no_e_pilot.write_policy(args.run, dataset, backend, policy, source, meta,
                                                  trials, runtime, codec, container, compression))
    scores = no_e_temporal.evaluate_panel(encodings, dataset, meta, args)
    no_e_pilot.write_csv(args.run / "scores.csv", scores)
    for score in scores:
        print(score["backend"], score["full_bytes"], score["score"], score["min_R"],
              score["max_A"], score["max_E"], score["windows_exceed_E_0_0625"])


if __name__ == "__main__":
    main()
