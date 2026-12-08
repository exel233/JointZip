# December artifact: selectable bounds and downstream quality

The case study compares two pools on the same complete evaluation file. The dense E-only pool has 144 error settings and one lossless candidate. The expanded pool contains those same 145 files plus 27 ER, 27 EA and 81 ERA candidates per backend. The score for a candidate comes from a fixed consumer. At a fixed budget the comparison chooses the highest measured score each pool can reach. At a fixed score it chooses the smallest measured complete file that reaches the target.

## Reproduce the reported comparisons

From the repository root, with Python 3.10 or later:

```sh
python -B scripts/verify_selectable_constraints.py
```

This command reads the full per-candidate classifier tables, checks the membership of each WeakShape pool, reconstructs the fixed-budget and fixed-accuracy rows and prints both file sizes. It also checks the actual bytes and SHA-256 digests of the eight distinct winning synthetic streams and the achieved minima/maxima for all 18 E-disabled files. It needs no external data, native codec, trained model or network connection.

| Material | Location |
| --- | --- |
| Synthetic streams and per-file scores | [December result files](../results/selectable_constraints/) |
| All five published consumer score tables, both frontier summaries and locked comparisons | [Published downstream results](../results/selectable_constraints/published/) |
| Input preparation, seeded WeakShape generator, compression grid, selector, validation and driver | [Joint E/R/A search](../code/experiments/vldb/era_joint_search_20261117/) |
| Candidate metadata with complete sizes, digests and relative archive paths | [Candidate index](../code/docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts/main_existing_files_candidates_5828.csv) |
| Per-window no-E candidates, encoding, fixed consumers and Pareto selection | [Structured consumers](../code/experiments/vldb/structured_consumers_20261124/) |
| MiniRocket, MLP, SBD, TS2Vec and respiratory readout adapters | [Published consumers](../code/experiments/vldb/published_consumers_20261125/) |
| November same-file analysis scripts | [Original reanalysis](../code/tmp/era_same_file_reanalysis_20261119/) and [expanded reanalysis](../code/tmp/era_same_file_reanalysis_20261119_v2/) |

The published-consumer tables include aggregate scores for both backends and unsuccessful or tied comparisons. Per-person predictions, clinical waveforms and trained weights are obtained or generated separately. The eight bundled streams contain only synthetic WeakShape waveforms. The historical illustration and companion PDF in the November artifact retain their original versions.

## Inputs for a new run

Run modules from the `code/` directory, with that directory on `PYTHONPATH`. `JOINTZIP_ARCHIVE_DIR` is the writable root for joint-search data and outputs. Its default is `code/local-data/joint-search/`. Under this root the native study uses `data/PREPARATION.json`, `data/prepared/` and `results/assembled/val/<condition-id>/`. Entries beginning with `./results/` in the candidate index are relative to that root. For a fresh native build follow the [build and experiment guide](EXPERIMENTS.md). `JOINTZIP_RUNTIME_CONFIG` points to a JSON file with a `runtime_environment` object containing the absolute paths for this installation (`MODERN_CODECS_PREFIX`, `JOINTZIP_PILOT_NATIVE_LIBS`, `JOINTZIP_PILOT_REPAIR`, `JOINTZIP_PILOT_ANCHORS`, and the codec bridge/configuration paths as applicable). Set these to the files produced by the native builds. Use a new writable results directory for a new scientific run.

- **WeakShape** is generated locally by `data_consumers.synthetic("WeakShape", split)`. The fixed seed is 20261117. The raw training file contains 256 windows and the case-study evaluation file contains 128 windows of 256 samples. In the retained files the evaluation split is named `val`. To exercise data generation independently using NumPy and SciPy, run `python -B -m experiments.vldb.era_joint_search_20261117.data_consumers self-test` from `code/`.
- **MIT-BIH heartbeats** come from [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/). The data preparation module downloads the provider records and annotations, excludes paced records, groups patients and forms the windows. The published task adapters fit on the original training signals.
- **Respiration** uses [BIDMC 1.0.0](https://physionet.org/content/bidmc/1.0.0/) development data. The [BIDMC preparation code](../code/experiments/vldb/ra_task_dependence_20261110/data_consumers.py) records the source checksums, splits and 125-to-5 Hz conversion. Point `JOINTZIP_BIDMC_DATA` to the prepared BIDMC data root. [CapnoBase](https://doi.org/10.5683/SP2/NLB8IT) is the external respiratory dataset for the original joint-search study. The [compatibility reader](../code/experiments/vldb/era_joint_search_20261117/compatibility/capno_mat73.py) reads its MATLAB v7.3 files. Obtain all real data under the providers' terms.

The no-E experiments try nine fixed native tolerances and a lossless candidate per window, with corrections disabled. `no_e_pilot.py` handles R and A individually. `ra_pilot.py` covers the measured RA panel. The historical replay expects the native candidate files, decoded arrays, per-window audits and completion receipts. Full native replay also depends on the matched codec installation, original input preparation and run manifests identified in the driver. This source snapshot does not recreate the authors' machine-specific freeze. The released per-file comparison can be verified without those inputs.

## External consumer implementations

| Consumer | Source used by the adapter |
| --- | --- |
| MiniRocket | [Author code at 0b1c245](https://github.com/angus924/minirocket/blob/0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6/code/minirocket.py). Supply the pinned file with `--upstream`. |
| MLP | [Wang et al. reference architecture](https://github.com/cauchyturing/UCR_Time_Series_Classification_Deep_Learning_Baseline/blob/3ecc8971fa768bd01ada7f3a613688255e6256c2/MLP.py). The local PyTorch implementation uses three fixed seeds. |
| SBD | [k-Shape reference at bfe27fd](https://github.com/TheDatumOrg/kshape-python/blob/bfe27fd3498afd837572807f4d2f9f078c592cd2/kshape/core.py). The study uses its distance in a retrieval consumer. |
| TS2Vec | [Upstream at b0088e1](https://github.com/yuezhihan/ts2vec/tree/b0088e14a99706c05451316dc6db8d3da9351163). The training script pins and checks this checkout. |
| EF7 | [RRest at f5022e7](https://github.com/peterhcharlton/RRest/tree/f5022e7029c5b6d6b8159b665dccc2c8f267976e). The local implementation applies the Welch readout to recorded respiratory inputs. |

The historical CPU MiniRocket environment used Python 3.10.10, NumPy 1.26.4, SciPy 1.11.4, scikit-learn 1.1.3 and Numba 0.65.0. The MLP and TS2Vec experiments used PyTorch 2.10.0 with CUDA 12.6. Source snapshots retain the individual modules' entry points and recorded model settings. Third-party sources and weights keep their providers' terms. For the original six-backend benchmark, follow [the existing guide](EXPERIMENTS.md).

