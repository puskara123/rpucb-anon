"""
Re-score saved best checkpoints under the sampled-negative protocol.

    python evaluate_sampled.py                       # the main matrix, every dataset
    python evaluate_sampled.py --datasets lastfm     # the pilot
    python evaluate_sampled.py --tag cap200          # a tagged set, e.g. the cap reruns

Evaluation only: no training, no model selection, nothing written to the
original results tree. Needs experiments/make_negatives.py to have been
run first. Under an hour on one GPU for all 150 checkpoints; GPU memory
stays where the original test pass put it (under 3 GB).

For every run found under --results-root it:

  1. rebuilds that seed's dataset exactly as training did (same seed, so
     the same validation carve, interaction counts and history bags),
     and restores the RNG state training had at model construction;
  2. builds the model from the run's own stored config and loads its best
     checkpoint, refusing it if the checkpoint's model, dataset, beta,
     seed or epoch disagree with the results file;
  3. computes full-catalog scores once per user batch through the same
     path evaluate_split uses, and from them both the full-catalog test
     metrics (compared against the stored ones -- the reproduction check)
     and the sampled metrics;
  4. writes results_sampled/<dataset>/<model>/seed<k>.json.

The output files carry the sampled metrics under the plain names
aggregate.py reads (HR@10, NDCG@10 from 99 negatives; HR@100, NDCG@100
from 999), so the existing tables and paired t-tests work unchanged:

    python aggregate.py --results-root results_sampled --metrics HR@10,NDCG@10,HR@100

Do not use --status on that root: it expects training-time fields these
files do not have. This script prints its own health summary.

Exit status is 1 if any checkpoint fails the reproduction check.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import checkpoint_path, load_checkpoint
from src.data.dataset import RecDataset
from src.models import MATRIX_MODELS
from src.models.registry import build_model
from src.reproducibility import set_global_seed
from src.sampled_eval import (
    N_LARGE,
    N_SMALL,
    PROTOCOL_DESCRIPTION,
    aggregate_view,
    evaluate_with_negatives,
    model_score_fn,
    popularity_score_fn,
    reproduction_check,
    sha256_file,
)
from src.utils import _seed_path, run_slug


def git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def capture_rng():
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
             "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def load_negatives(manifest, dataset_name, data_root, data_dir):
    entry = manifest.get("datasets", {}).get(dataset_name)
    if entry is None:
        raise SystemExit(f"{dataset_name}: no entry in the negatives manifest -- "
                         f"run experiments/make_negatives.py first")
    path = Path(data_root) / entry["file"]
    if not path.is_file():
        raise SystemExit(f"{dataset_name}: {path} is missing")
    digest = sha256_file(path)
    if digest != entry["sha256"]:
        raise SystemExit(f"{dataset_name}: {path} does not match its manifest hash "
                         f"({digest[:12]} vs {entry['sha256'][:12]})")

    ds_manifest = Path(data_dir) / "manifest.json"
    if ds_manifest.is_file() and entry.get("rating_files_sha256"):
        files = json.loads(ds_manifest.read_text()).get("files", {})
        current = {k: v.get("sha256") for k, v in files.items()}
        if current != entry["rating_files_sha256"]:
            raise SystemExit(f"{dataset_name}: the rating files changed since the negatives "
                             f"were generated; they no longer describe this data")

    array = np.load(path)
    if array.shape[1] < N_LARGE:
        raise SystemExit(f"{dataset_name}: {path} has {array.shape[1]} negatives per user, "
                         f"need {N_LARGE}")
    return torch.from_numpy(array.astype(np.int64)), entry


def discover_runs(results_root, dataset_name, models, tag, seeds):
    """{seed: [(model, results_payload, results_path)]} for runs that exist."""
    by_seed = {}
    for model in models:
        cell = Path(results_root) / dataset_name / run_slug(model, tag)
        for path in sorted(cell.glob("seed*.json")):
            try:
                payload = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                print(f"  [skip] unreadable {path}")
                continue
            seed = payload.get("seed")
            if seeds and seed not in seeds:
                continue
            by_seed.setdefault(seed, []).append((model, payload, path))
    return by_seed


def integrity_problem(restored, model, dataset_name, seed, config, payload):
    stored = restored["config"]
    for key, expected in (("model", model), ("dataset", dataset_name),
                          ("beta", config.get("beta"))):
        if stored.get(key) != expected:
            return f"checkpoint holds {key}={stored.get(key)!r}, results file says {expected!r}"
    if restored["seed"] != seed:
        return f"checkpoint trained at seed {restored['seed']}, results file says {seed}"
    best = payload.get("best_epoch")
    if best is not None and restored["epoch"] != best:
        return f"checkpoint is epoch {restored['epoch']}, results file says best_epoch {best}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=None, help="comma-separated; default all in the manifest")
    parser.add_argument("--models", default=None, help="comma-separated registry keys; default all")
    parser.add_argument("--seeds", default=None, help="comma-separated; default every seed found")
    parser.add_argument("--tag", default=None, help="evaluate a tagged run set instead of the main matrix")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--out-root", default="results_sampled")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--manifest", default="data/negatives_manifest.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true", help="re-score runs that already have output")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        sys.exit(f"{manifest_path} not found -- run experiments/make_negatives.py first")
    manifest = json.loads(manifest_path.read_text())

    datasets = (args.datasets.split(",") if args.datasets
                else sorted(manifest.get("datasets", {})))
    models = args.models.split(",") if args.models else sorted(MATRIX_MODELS)
    seeds = {int(s) for s in args.seeds.split(",")} if args.seeds else None

    eval_sha = git("rev-parse", "HEAD")
    eval_dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    print(f"device: {device}   evaluator git SHA: {(eval_sha or '?')[:12]}"
          f"{'  (UNCOMMITTED CHANGES)' if eval_dirty else ''}")
    print(f"protocol: HR@10/NDCG@10 vs {N_SMALL} negatives, HR@100/NDCG@100 vs {N_LARGE}\n")

    verdicts, written, skipped = {"exact": 0, "within_one_hit": 0, "FAILED": 0}, 0, 0
    refused, failures = [], []

    for dataset_name in datasets:
        data_dir = Path(args.data_root) / dataset_name
        by_seed = discover_runs(args.results_root, dataset_name, models, args.tag, seeds)
        if not by_seed:
            print(f"[{dataset_name}] no runs under {args.results_root}/")
            continue
        negatives_cpu, neg_entry = load_negatives(manifest, dataset_name, args.data_root, data_dir)
        print(f"[{dataset_name}] negatives {neg_entry['sha256'][:12]}  "
              f"{sum(len(v) for v in by_seed.values())} runs across seeds {sorted(by_seed)}")

        for seed in sorted(by_seed):
            runs = by_seed[seed]
            base = runs[0][1]["config"]

            # Exactly what main.py does before building a model.
            set_global_seed(seed, deterministic=False)
            dataset = RecDataset(base["data_path"], base["num_negatives"], seed=seed)
            rng_state = capture_rng()

            if negatives_cpu.size(0) != dataset.num_users:
                sys.exit(f"{dataset_name}: negatives cover {negatives_cpu.size(0)} users, "
                         f"dataset has {dataset.num_users}")
            rows = dataset.interaction_rows.to(device)
            cols = dataset.interaction_cols.to(device)
            negatives = negatives_cpu.to(device)

            _, pop_sampled, _ = evaluate_with_negatives(
                popularity_score_fn(dataset, device), dataset, device, cols, negatives, base)

            for model_name, payload, results_path in runs:
                out_path = _seed_path(dataset_name, model_name, seed, args.out_root, args.tag)
                if out_path.is_file() and not args.force:
                    skipped += 1
                    continue
                config = payload["config"]
                if (config["data_path"], config["num_negatives"]) != (base["data_path"], base["num_negatives"]):
                    refused.append(f"{results_path}: data settings differ from the other runs at this seed")
                    continue

                ckpt = checkpoint_path(dataset_name, run_slug(model_name, args.tag), seed,
                                       root=args.checkpoint_root, create=False)
                if not (ckpt.is_file() and ckpt.stat().st_size > 0):
                    refused.append(f"{dataset_name}/{model_name}/seed{seed}: no checkpoint at {ckpt}")
                    continue

                t0 = time.perf_counter()
                restore_rng(rng_state)
                model = build_model(model_name, dataset, config).to(device)
                restored = load_checkpoint(ckpt, model, map_location=device)
                model.to(device)

                problem = integrity_problem(restored, model_name, dataset_name, seed, config, payload)
                if problem:
                    refused.append(f"{dataset_name}/{model_name}/seed{seed}: {problem}")
                    del model
                    continue

                full, sampled, expected = evaluate_with_negatives(
                    model_score_fn(model, dataset, device, rows, cols, config),
                    dataset, device, cols, negatives, config)
                check = reproduction_check(full, payload.get("test_metrics", {}))
                verdicts[check["verdict"]] += 1
                if check["verdict"] == "FAILED":
                    failures.append(f"{dataset_name}/{model_name}/seed{seed}")

                save_json(out_path, {
                    "dataset": dataset_name,
                    "model": model_name,
                    "seed": seed,
                    "tag": args.tag,
                    "protocol": PROTOCOL_DESCRIPTION,
                    "test_metrics": aggregate_view(sampled),
                    "sampled_metrics": sampled,
                    "expected_sampled_metrics": expected,
                    "popularity_reference_sampled": pop_sampled,
                    "full_catalog_check": check,
                    "config": config,
                    "source": {
                        "results_file": str(results_path),
                        "checkpoint": str(ckpt),
                        "checkpoint_sha256": sha256_file(ckpt),
                        "best_epoch": restored["epoch"],
                        "negatives_file": neg_entry["file"],
                        "negatives_sha256": neg_entry["sha256"],
                    },
                    "provenance": {
                        "train_git_sha": (payload.get("provenance") or {}).get("git_sha"),
                        "eval_git_sha": eval_sha,
                        "eval_git_dirty": eval_dirty,
                        "torch": torch.__version__,
                        "device": str(device),
                        "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                })
                written += 1

                s10, s100 = sampled[f"S{N_SMALL}_HR@10"], sampled[f"S{N_LARGE}_HR@100"]
                e10 = expected[f"S{N_SMALL}_HR@10_expected"]
                print(f"  {model_name:<18} seed{seed}  S{N_SMALL} HR@10 {s10:.4f} "
                      f"(expected {e10:.4f})  S{N_LARGE} HR@100 {s100:.4f}  "
                      f"full-catalog check: {check['verdict']}  ({time.perf_counter() - t0:.1f}s)")

                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            print(f"  popularity          seed{seed}  S{N_SMALL} HR@10 "
                  f"{pop_sampled[f'S{N_SMALL}_HR@10']:.4f}  "
                  f"S{N_LARGE} HR@100 {pop_sampled[f'S{N_LARGE}_HR@100']:.4f}")
            del rows, cols, negatives, dataset

    print(f"\n=== summary ===\n  written {written}, already present {skipped}, refused {len(refused)}")
    print(f"  full-catalog reproduction: exact {verdicts['exact']}, "
          f"within one hit {verdicts['within_one_hit']}, FAILED {verdicts['FAILED']}")
    for line in refused:
        print(f"  refused: {line}")
    for line in failures:
        print(f"  FAILED reproduction: {line}")
    if eval_dirty:
        print("  ! evaluator ran with uncommitted changes; commit and re-run with --force "
              "before reporting these numbers")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()