# Adaptive Embedding Masking for Multi-Interest Recommendation

**Anonymous Author(s)**  
Affiliation withheld for double-blind review

Code for the paper *Adaptive Embedding Masking for Multi-Interest Recommendation*.
It implements **RP-UCB** (Relative Parametric Upper Confidence Bound), a learned
per-dimension soft mask over a single user (and item) embedding, together with the
three base models it is added to (DeepCF, MIND, DCM), the ten model variants
compared in the paper, and the full evaluation pipeline.

The algorithms and the experimental protocol are specified in
[PSEUDOCODE.md](PSEUDOCODE.md). Every block there names the source file that
implements it.

---

## Overview

A multi-interest model gives each user `K` embeddings and scores an item with the
best-matching one. This is equivalent to one `K·d`-dimensional user vector with a
mask that can take only `K` fixed block-shaped values. RP-UCB instead keeps **one**
`d`-dimensional embedding and learns a soft weight in `[0, 1]` for every dimension,
for both users and items, so the weight a dimension receives in a score depends on
the user and the item. It needs one embedding and one nearest-neighbour lookup per
user instead of `K`, and the masked item embeddings can still be precomputed for
maximum inner product search.

The mask for an entity `x` (a user or an item) is

```
eps_x = max(0, ln( n_bar / max(1, N_x) ))
m_x   = clamp( sigmoid(w_x) + beta * sigmoid(gamma) * eps_x,  0, 1 )
```

where `w_x` is a learnable per-entity vector, `gamma` is a learnable vector shared
by all entities of the same type, `N_x` is the entity's training interaction count,
`n_bar` is the mean count over entities of that type, and `beta` is the one tuned
hyperparameter. The exploration term `eps_x` is zero for entities at or above the
average and keeps more dimensions open for under-observed ones. Setting `beta = 0`
gives a static gate. An L1 penalty on the masks of well-observed entities
(`N_x >= n_bar`, lambda = 1e-4) is added to each base model's loss.

The mask is implemented in `src/models/rpucb_mask.py`.

---

## Models

Ten models are compared, three base models and seven RP-UCB variants. Run them with
`--model <key>`.

| Key | Paper name | User embeddings | Mask |
|---|---|---|---|
| `deepcf` | DeepCF | 1 x 64 | none |
| `deepcf_rpucb` | DeepCF + RP-UCB | 1 x 64 | user, item |
| `deepcf_rpucb_attn` | DeepCF + RP-UCB + Attn | 1 x 64 | user, item |
| `mind` | MIND | up to 5 x 64 | none |
| `mind_rpucb_multi` | MIND + RP-UCB (multi) | up to 5 x 64 | one shared user mask, item |
| `mind_rpucb` | MIND + RP-UCB (K=1) | 1 x 64 | user, item |
| `dcm` | DCM | 7 x 64 | none |
| `dcm_rpucb_multi` | DCM + RP-UCB (7 heads) | 7 x 64 | per head, item |
| `dcm_rpucb_kd` | DCM + RP-UCB (Kd) | one 448-dim vector, projected to 64 | user, item |
| `dcm_rpucb_d` | DCM + RP-UCB (d) | 1 x 64 | user, item |

`configs/models/` has one file per model. There is also `dcm_rpucb_shared.yaml`,
a DCM variant with one shared mask that is not part of the paper's tables.

Baselines follow their papers in mechanism and loss, with two deliberate
simplifications that apply to every model in a family. MIND and DCM share one
interaction-based item tower (no ID or side features), and histories are treated as
unordered bags of up to 50 items. DeepCF is trained end to end from scratch rather
than pre-trained. Losses: binary cross-entropy for DeepCF, sampled softmax for MIND
and DCM, with eight uniformly sampled negatives per positive. DCM's logQ correction
is implemented, but it is a constant under uniform sampling. See PSEUDOCODE.md for
the details.

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The unit tests run on a CPU in seconds with synthetic data:

```bash
pip install pytest
python -m pytest
```

---

## Data

Five datasets are used, none of which is filtered further:

| Dataset | Users | Items | Interactions | Sparsity | Source |
|---|---|---|---|---|---|
| ml-1m | 6,040 | 3,706 | 1,000,209 | 95.53% | DeepCF release |
| lastfm | 1,741 | 2,665 | 69,149 | 98.51% | DeepCF release |
| citeulike-a | 5,551 | 16,980 | 204,986 | 99.78% | CiteULike-a raw `users.dat` |
| AMusic | 1,776 | 12,929 | 46,087 | 99.80% | DeepCF release |
| AToy | 3,137 | 33,953 | 84,642 | 99.92% | DeepCF release |

The rating files are not in this repository. Each `data/<dataset>/manifest.json`
holds the expected statistics and the SHA-256 of the files, so a copy can be checked.
The datasets are public: the download location is given in each dataset config
(`configs/datasets/<dataset>.yaml`) and in the `source` field of its manifest.

1. **ml-1m, lastfm, AMusic, AToy.** They come already split leave-one-out
   (`<dataset>.train.rating`, `<dataset>.test.rating`). Put the two files under
   `data/<dataset>/` as `train.rating` and `test.rating`, then validate them and
   write the manifest:

   ```bash
   python -m src.data.preprocess.deepcf_dropin --dataset ml-1m
   ```

2. **citeulike-a.** It ships only as the raw `users.dat`, which has no timestamps,
   so one test item per user is held out at random with a fixed seed (42):

   ```bash
   python -m src.data.preprocess.citeulike
   ```

3. **Check every dataset against its manifest:**

   ```bash
   python experiments/verify_data.py
   ```

**Splits.** The test item is each user's latest interaction (leave-one-out) on the four
DeepCF datasets and one random item per user on CiteULike-a. One random training
interaction per user (redrawn for each seed) is held out for validation, and the
interaction counts `N_x` come from the remaining training data only.

---

## Running experiments

A single model on a single dataset (three seeds by default):

```bash
python main.py --model mind_rpucb --dataset ml-1m
python main.py --model dcm_rpucb_d --dataset AMusic --runs 3
```

The full matrix (5 datasets x 10 models x 3 seeds), resumable:

```bash
bash experiments/run_matrix.sh
bash experiments/run_matrix.sh --dry-run     # 1 seed, 2 epochs, to estimate cost
```

Runs use seeds `42, 43, 44` (`base_seed` in `configs/base.yaml`; override with
`--runs` or `--seeds`). Training uses Adam with a cosine learning-rate schedule
(`lr = 1e-3`, `d = 64`), up to 100 epochs, and early stopping on validation HR@100
with patience 10. Batch sizes are per dataset in `configs/datasets/`: 1024 for
ml-1m, 256 for lastfm, citeulike-a and AToy, and 64 for AMusic. Checkpoints go to
`checkpoints/` and per-run results to `results/` (both ignored by git).

### Choosing beta

`beta` is the only hyperparameter tuned, on validation data only, with one value per
model family. The values reported in the paper are:

| Family | beta |
|---|---|
| DeepCF | 0 (static gate) |
| MIND | 0.25 |
| DCM | 1 |

The sweep and the selection are:

```bash
./experiments/tune_beta.sh                  # sweep the beta grid
python select_beta.py                       # report the choice on validation data
python select_beta.py --write               # write it into configs/models/*.yaml
```

A single run can also override it, with a tag so the output cannot overwrite the
main matrix: `python main.py --model mind_rpucb --dataset lastfm --beta 0.25 --tag beta0.25`.

---

## Evaluation

`main.py` evaluates every run on the **full catalog**: the held-out test item is ranked
against all items the user has not interacted with in training or validation. It
reports HR@10, HR@100, NDCG@10, Coverage@10 and ILD@10. Coverage and ILD are computed
from the full-catalog top-10 lists.

The paper's main tables (HR@10, HR@100, NDCG@10) use the **sampled protocol** of
DeepCF instead: the test item is ranked against 99 random negatives for HR@10 and
NDCG@10, and against 999 for HR@100. It re-scores the saved best checkpoints and does
not train anything:

```bash
python experiments/make_negatives.py        # once: freeze the sampled negatives
python evaluate_sampled.py                  # writes results_sampled/
```

Tables, the paired t-tests and a progress check come from the results trees:

```bash
python aggregate.py                         # full-catalog tables + significance tests
python aggregate.py --status                # which runs are present or missing
```

`full_matrix_report.txt` and `sampled_report.txt` are the aggregated reports
(means and standard deviations over three seeds) for the full-catalog and sampled
protocols. The tables in the paper are taken from them.

---

## Repository structure

```
.
├── main.py                  # entry point: train + evaluate one model, or the matrix
├── evaluate_sampled.py      # re-score saved checkpoints under the sampled protocol
├── aggregate.py             # tables and paired t-tests from the results trees
├── select_beta.py           # beta selection on validation data
├── PSEUDOCODE.md            # algorithms and the full experimental protocol
├── configs/
│   ├── base.yaml            # shared settings
│   ├── datasets/            # one file per dataset
│   └── models/              # one file per model
├── data/<dataset>/          # manifest.json (tracked); rating files (not tracked)
├── experiments/             # run_matrix.sh, tune_beta.sh, make_negatives.py, verify_data.py
├── src/
│   ├── models/              # rpucb_mask.py, the three base models and their RP-UCB variants
│   ├── data/                # dataset loading and preprocessing
│   ├── train.py, evaluate.py, sampled_eval.py, losses.py, metrics.py, ...
└── tests/                   # unit tests (CPU only)
```