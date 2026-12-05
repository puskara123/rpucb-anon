"""
Generate and freeze the sampled-evaluation negatives. Run once, from the
repo root, before evaluate_sampled.py:

    python experiments/make_negatives.py

CPU only, about a minute for all five datasets. Writes, per dataset,

    data/<dataset>/test_negatives_999.npy    [num_users, 999] int32, row u = user u

and records every file's sha256 in

    data/negatives_manifest.json             (tracked by git; the .npy files are not)

The manifest also records the sha256 of the rating files the negatives
were drawn from, copied out of each dataset's own manifest. The evaluator
checks both, so negatives can never be paired with a different version of
the data or silently regenerated between evaluations.

Regenerating is refused if a file already exists with different
contents -- every sampled number computed so far would then refer to
negatives that no longer exist. --force overrides, and should only be
used before any evaluation has been run.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import _read_pairs  # noqa: E402
from src.sampled_eval import (  # noqa: E402
    N_LARGE,
    N_SMALL,
    NEGATIVES_SEED,
    PROTOCOL_DESCRIPTION,
    build_negatives,
    negatives_filename,
    sha256_file,
)


def save_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def save_array(path, array):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def load_dataset_files(data_dir):
    train = _read_pairs(data_dir / "train.rating")
    test = _read_pairs(data_dir / "test.rating")
    num_users = max(u for u, _ in train + test) + 1
    num_items = max(i for _, i in train + test) + 1

    test_item = {}
    for u, i in test:
        if u in test_item:
            raise ValueError(f"{data_dir}: user {u} has more than one test row")
        test_item[u] = i
    missing = [u for u in range(num_users) if u not in test_item]
    if missing:
        raise ValueError(f"{data_dir}: {len(missing)} users have no test row, e.g. {missing[:5]}")

    user_train_items = {}
    for u, i in train:
        user_train_items.setdefault(u, set()).add(i)
    return user_train_items, test_item, num_users, num_items


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--datasets", default=None,
                        help="comma-separated; default every data/<name>/ with a manifest.json")
    parser.add_argument("--manifest", default="data/negatives_manifest.json")
    parser.add_argument("--seed", type=int, default=NEGATIVES_SEED)
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing negatives with different contents")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    datasets = (args.datasets.split(",") if args.datasets else
                sorted(p.parent.name for p in data_root.glob("*/manifest.json")))
    if not datasets:
        sys.exit(f"no datasets found under {data_root}/ -- run from the repo root")

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    manifest.update({
        "version": 1,
        "n_negatives_stored": N_LARGE,
        "n_negatives_small_protocol": N_SMALL,
        "seed": args.seed,
        "protocol": PROTOCOL_DESCRIPTION,
        "sampler": ("per-user random.Random seeded with "
                    "'rpucb-test-negatives|<dataset>|seed=<seed>|user=<u>'; first "
                    f"{N_LARGE} non-interacted items of a random permutation"),
    })
    manifest.setdefault("datasets", {})

    print(f"{'dataset':<12} {'users':>6} {'items':>6} {'min pool':>8} {'secs':>6}  sha256")
    for name in datasets:
        data_dir = data_root / name
        t0 = time.perf_counter()
        user_train_items, test_item, num_users, num_items = load_dataset_files(data_dir)
        array, min_pool = build_negatives(user_train_items, test_item, num_users, num_items,
                                          N_LARGE, name, seed=args.seed)

        out_path = data_dir / negatives_filename(N_LARGE)
        if out_path.is_file() and not args.force:
            tmp = out_path.with_name(out_path.name + ".check.tmp")
            save_array(tmp, array)
            same = sha256_file(tmp) == sha256_file(out_path)
            tmp.unlink()
            if not same:
                sys.exit(f"{out_path} exists with different contents. Sampled results may "
                         f"already refer to it; use --force only if none do.")
        save_array(out_path, array)
        digest = sha256_file(out_path)

        rating_hashes = {}
        ds_manifest = data_dir / "manifest.json"
        if ds_manifest.is_file():
            files = json.loads(ds_manifest.read_text()).get("files", {})
            rating_hashes = {k: v.get("sha256") for k, v in files.items()}

        manifest["datasets"][name] = {
            "file": str(out_path.relative_to(data_root)),
            "sha256": digest,
            "shape": list(array.shape),
            "num_users": num_users,
            "num_items": num_items,
            "min_pool": int(min_pool),
            "rating_files_sha256": rating_hashes,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(f"{name:<12} {num_users:>6} {num_items:>6} {min_pool:>8} "
              f"{time.perf_counter() - t0:>6.1f}  {digest[:16]}")

    save_json(manifest_path, manifest)
    print(f"\nmanifest: {manifest_path}  (commit this file; the .npy files stay out of git)")


if __name__ == "__main__":
    main()