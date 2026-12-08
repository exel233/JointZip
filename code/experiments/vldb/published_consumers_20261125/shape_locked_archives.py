"""Use the original MITBIH codec on six VAL-selected classifier configurations.

Run inside the original Ubuntu WSL environment from the project root:
python3 -m experiments.vldb.published_consumers_20261125.shape_locked_archives
"""
import csv
import shutil
from pathlib import Path

from experiments.vldb.era_joint_search_20261117 import compression, runtime as rt


ORIGINAL = rt.EXTERNAL
DEST = ORIGINAL.with_name("JointZip_published_locked_test_20261125")
RESULTS = DEST / "results"
DOCS = rt.ROOT / "docs/vldb/published_consumers_20261125"
INDEX = rt.ROOT / "docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts/main_existing_files_candidates_5828.csv"
BINDING_SHA = "b1af6749e69909ad8bbea83bd68b151e2033c1b20fa3efb79d10af1231c4502a"
POINTS = {
    "MITBIH_sz3_L16_ER_94f9aa031fb3": "MLP",
    "MITBIH_zfp_L16_E_9ae492a696e9": "MiniRocket",
    "MITBIH_sz3_L16_E_73411254c86f": "MLP",
    "MITBIH_sz3_L16_E_f7fe5c5d42f9": "MiniRocket",
    "MITBIH_sz3_L16_EA_1ec440a97d03": "MiniRocket",
    "MITBIH_zfp_L16_EA_c889a749290c": "MiniRocket",
}


def windows_path(path):
    p = Path(path)
    if p.parts[:2] != ("/", "mnt") or len(p.parts[2]) != 1:
        raise ValueError(f"Unknown WSL mount {path}")
    return p.parts[2].upper() + ":/" + "/".join(p.parts[3:])


def main(precompute_zfp=False, ready_snapshot=False):
    results = RESULTS / "zfp_work" if precompute_zfp else RESULTS
    rt.RUN = DEST / "progress"
    if precompute_zfp:
        rt.RUN = DEST / "zfp_progress"
    rt.SCRATCH = Path("/dev/shm/jointzip_published_locked_test")
    binding_path = rt.DATA / "TEST_BINDING.json"
    prep_path = rt.DATA / "PREPARATION.json"
    binding = rt.read(binding_path)
    if rt.sha(binding_path) != BINDING_SHA or rt.sha(prep_path) != binding["preparation_sha256"]:
        raise RuntimeError("The original TEST binding or preparation changed")
    token = binding["freeze_token"]
    info = binding["datasets"]["MITBIH"]
    for rec in info["artifacts"] + info["sources"]:
        path = rt.DATA / rec["path"]
        if path.stat().st_size != rec["bytes"] or rt.sha(path) != rec["sha256"]:
            raise RuntimeError(f"Invalid source: {path}")
    metadata = {"MITBIH": rt.read(prep_path)["datasets"]["MITBIH"]}
    metadata["MITBIH"]["splits"]["test"] = info
    with INDEX.open(newline="") as src:
        index = {r["condition_id"]: r for r in csv.DictReader(src) if r["condition_id"] in POINTS}
    if set(index) != set(POINTS):
        raise RuntimeError("Missing validation condition")

    cache = DEST / ("zfp_native_cache" if precompute_zfp else "native_cache")
    manifest = []
    for key, model in POINTS.items():
        if precompute_zfp and key != "MITBIH_zfp_L16_EA_c889a749290c":
            continue
        val = index[key]
        spec = compression.spec("MITBIH", val["backend"], int(val["L"]), val["family"],
                                val["epsilon"], val["rho"], val["tau"], val["origin"])
        if spec["condition_id"] != key:
            raise RuntimeError(f"VAL parameter identity differs for {key}")
        old = ORIGINAL / "results/assembled/test" / key
        if (old / "COMPLETE.json").is_file():
            folder = old
            provenance = "original TEST"
        else:
            folder = results / "assembled/test" / key
            provenance = "independent extension of original TEST"
            if not (folder / "COMPLETE.json").is_file():
                if ready_snapshot:
                    continue
                # Preserve the frozen native-candidate snapshots. The original implementation
                # verifies cache lookup identities and writes only the private copies.
                subdir = Path("MITBIH/test") / spec["backend"]
                (cache / subdir).mkdir(parents=True, exist_ok=True)
                for src in (ORIGINAL / "work/native_cache" / subdir).glob("*.sqlite3"):
                    dst = cache / subdir / src.name
                    if not dst.exists():
                        tmp = dst.with_suffix(".copying")
                        shutil.copyfile(src, tmp)
                        tmp.replace(dst)
                compression.compress(metadata, [spec], "test", 4, token, results, cache)
            # assemble's file decoder checks reconstruction equality with chunk output,
            # then audits the enabled contracts for every source window.
            compression.assemble(metadata, [spec], "test", token, results)
        receipt = rt.read(folder / "COMPLETE.json")
        for name, digest in receipt["files"].items():
            if rt.sha(folder / name) != digest:
                raise RuntimeError(f"Checksum mismatch: {folder / name}")
        cost = receipt["cost"]
        if (receipt["spec"] != {k: v for k, v in spec.items() if k != "origin"}
                or receipt["protocol_sha256"] != token or cost["split"] != "TEST"
                or cost["n_windows"] != info["n"] or cost["enabled_numerical_pass"] != info["n"]
                or cost["full_bytes"] != (folder / "stream.jzf").stat().st_size):
            raise RuntimeError(f"Inconsistent complete-file receipt for {key}")
        if precompute_zfp:
            target = RESULTS / "assembled/test" / key
            if target.exists() or (RESULTS / "chunks/test" / key).exists():
                print("The sequential worker owns this condition; keeping the isolated copy.", flush=True)
                return
            pending = target.with_name(key + ".ready")
            pending.mkdir(parents=True, exist_ok=True)
            for name in receipt["files"]:
                shutil.copyfile(folder / name, pending / name)
                if rt.sha(pending / name) != receipt["files"][name]:
                    raise RuntimeError(f"Transfer checksum mismatch: {name}")
            cost.update(reconstruction_path=str(target / "decoded.npy"), stream_path=str(target / "stream.jzf"))
            rt.write(pending / "COMPLETE.json", receipt)
            pending.rename(target)
            print(f"Preassembled {key} in {target}: {cost['full_bytes']} bytes", flush=True)
            return
        manifest.append(dict(consumer=model, condition_id=key, val_condition_id=key,
                             backend=spec["backend"], family=spec["family"], epsilon=spec["epsilon"],
                             rho=spec["rho"], tau=spec["tau"], val_bytes=int(val["full_bytes"]),
                             full_bytes=cost["full_bytes"], n_windows=info["n"], n_groups=info["n_groups"],
                             reconstruction_path=windows_path(folder / "decoded.npy"),
                             reconstruction_sha256=receipt["files"]["decoded.npy"],
                             stream_path=windows_path(folder / "stream.jzf"), stream_sha256=receipt["files"]["stream.jzf"],
                             test_values_sha256=info["artifacts"][0]["sha256"], test_binding_sha256=BINDING_SHA,
                             protocol_sha256=token, provenance=provenance))
        target = (DEST / "ready_archives.csv" if ready_snapshot
                  else DOCS / "shape_locked_test_archives.csv")
        tmp = target.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as dest:
            out = csv.DictWriter(dest, fieldnames=manifest[0].keys())
            out.writeheader()
            out.writerows(manifest)
        tmp.replace(target)
        print(f"manifest {key}: {cost['full_bytes']} bytes", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--precompute-zfp", action="store_true",
                       help="independently prepare the locked ZFP EA archive in parallel with SZ3")
    modes.add_argument("--ready-snapshot", action="store_true",
                       help="export currently verified archives to a separate manifest without encoding")
    args = parser.parse_args()
    main(args.precompute_zfp, args.ready_snapshot)
