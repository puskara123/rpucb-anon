"""
Sampled-negative evaluation: the DeepCF protocol, as a secondary metric.

Full-catalog ranking stays the primary evaluation. This module re-scores
the saved best checkpoints so the project can also report numbers on the
scale DeepCF and the earlier preliminary report used:

    HR@10, NDCG@10    the held-out item vs 99 random negatives (100 candidates)
    HR@100, NDCG@100  the held-out item vs 999 random negatives (1,000 candidates)

HR@100 cannot be reported on the 99-negative candidate set: with 100
candidates the positive is always in the top 100, so it would be 1.0 for
every model. The 999-negative set gives it the same meaning HR@10 has on
the 99-negative set -- roughly "is the item in the top 10% of candidates".

Design decisions, and why:

  One stored sample per user, nested. Each user gets 999 negatives drawn
  in random order; the 99-negative protocol uses the first 99 of them.
  The first k of a uniformly random ordered sample are themselves a
  uniformly random k-subset, so both protocols are proper uniform samples
  and come from one file with one hash.

  The same negatives for every model and every seed. Comparisons stay
  paired, so the noise from which negatives happened to be drawn cancels
  between models instead of adding to every difference.

  The pool is everything the user never interacted with in the original
  train.rating or test.rating. Every seed's validation item comes out of
  train.rating, so one file serves all three seeds. It is also exactly
  the set of items the full-catalog test ranking competes against (train
  and val masked to -inf), which is what makes the analytic cross-check
  below exact rather than approximate in its population.

  Scores are not recomputed. The full-catalog score matrix from the
  verified fast path (the one tests/test_scoring_equivalence.py checks for
  all eleven models) is computed once per user batch; the sampled metrics
  gather 100 or 1,000 columns from it. No new scoring code, and the
  sampled scores are by construction the ones behind the primary metrics.

  The same tie convention as the primary evaluation (`mid` by default),
  via the same function. Under `optimistic`, a MIND user with no training
  history -- every score exactly 0.0 -- would be a free hit again.

Two checks run on every checkpoint:

  Reproduction. The full-catalog test metrics are recomputed in the same
  pass and compared with the ones stored at training time. A checkpoint
  that does not reproduce its own numbers was reloaded into the wrong
  model or the wrong data, and its sampled numbers would be meaningless.

  Analytic expectation. Given each user's full-catalog standing, the
  number of sampled negatives that outrank the positive is hypergeometric,
  so the expected sampled hit rate can be computed with no sampling noise
  at all. The empirical value should sit close to it; a large gap means a
  bug in the sampling or the gathering. Ties are folded in at the weight
  the tie policy gives them, which makes this approximate when ties are
  common -- it is a check, not a reported metric.
"""

import hashlib
import random
from collections import defaultdict

import numpy as np
import torch

from .evaluate import _apply_exclusions, _warm_mask, encode_catalog
from .metrics import (
    DEFAULT_TIE_ATOL,
    DEFAULT_TIE_POLICY,
    FullCatalogMetrics,
    hit_rate_at_k,
    ndcg_at_k,
    ranks_of_positives,
)

NEGATIVES_SEED = 42
N_LARGE = 999                  # stored per user
N_SMALL = 99                   # the DeepCF protocol: first 99 of the stored 999

SMALL_HR_KS = (1, 5, 10)
SMALL_NDCG_KS = (10,)
LARGE_HR_KS = (100,)
LARGE_NDCG_KS = (100,)

TIE_WEIGHT = {"optimistic": 0.0, "mid": 0.5, "pessimistic": 1.0}

PROTOCOL_DESCRIPTION = {
    "name": "sampled-negatives",
    "HR@10, NDCG@10 (and HR@1, HR@5)": f"held-out item vs {N_SMALL} random negatives",
    "HR@100, NDCG@100": f"held-out item vs {N_LARGE} random negatives",
    "negative pool": "items the user never interacted with in train.rating or test.rating",
    "nesting": f"the {N_SMALL}-negative set is the first {N_SMALL} of the stored {N_LARGE}",
    "shared": "identical negatives for every model and every seed",
    "users": "all test users",
}


def negatives_filename(n=N_LARGE):
    return f"test_negatives_{n}.npy"


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------- negatives

def _user_rng(dataset_name, user, seed):
    """
    One generator per user, seeded from a string. Python hashes string
    seeds with SHA-512, so this is stable across platforms and versions,
    and a user's negatives do not depend on how many other users exist or
    the order they are processed in.
    """
    return random.Random(f"rpucb-test-negatives|{dataset_name}|seed={seed}|user={user}")


def sample_user_negatives(excluded, num_items, n, dataset_name, user, seed=NEGATIVES_SEED):
    """
    `n` distinct items outside `excluded`, uniformly at random, in random
    order.

    Draws the first `n + len(excluded)` items of a uniformly random
    permutation of the catalog and drops the excluded ones. That prefix
    is guaranteed to hold at least `n` eligible items, and the first `n`
    eligible items of a random permutation are a uniform random ordered
    sample of the eligible pool -- without building a list of the pool,
    which on AToy would be 34k entries per user.
    """
    pool = num_items - len(excluded)
    if pool < n:
        raise ValueError(
            f"{dataset_name} user {user}: only {pool} eligible items, cannot "
            f"sample {n} negatives"
        )
    rng = _user_rng(dataset_name, user, seed)
    draw = rng.sample(range(num_items), min(num_items, n + len(excluded)))
    out = [i for i in draw if i not in excluded][:n]
    assert len(out) == n
    return out


def build_negatives(user_train_items, test_item, num_users, num_items, n, dataset_name,
                    seed=NEGATIVES_SEED):
    """
    [num_users, n] int32, row u for user u. Returns (array, smallest pool).

    `user_train_items` and `test_item` must come from the original rating
    files, before any validation carve, so the excluded set is the same
    for every seed.
    """
    out = np.empty((num_users, n), dtype=np.int32)
    min_pool = num_items
    for u in range(num_users):
        excluded = set(user_train_items.get(u, ()))
        excluded.add(test_item[u])
        min_pool = min(min_pool, num_items - len(excluded))
        out[u] = sample_user_negatives(excluded, num_items, n, dataset_name, u, seed)
    return out, min_pool


# ---------------------------------------------------------------- ranking

def sampled_ranks(scores, positives, negatives, tie_policy=DEFAULT_TIE_POLICY,
                  tie_atol=DEFAULT_TIE_ATOL):
    """
    Rank of each positive among itself plus its sampled negatives.

    Args:
        scores: [B, num_items] full-catalog scores with exclusions applied.
        positives: [B] held-out item ids.
        negatives: [B, n] sampled item ids.

    A negative that is -inf here is an item the user trained on, which
    means the negatives file and the data disagree. That raises rather
    than ranks: it would otherwise quietly count as an easy negative.
    """
    if (negatives == positives.unsqueeze(1)).any():
        raise ValueError("a sampled negative is the user's own held-out item")
    neg_scores = scores.gather(1, negatives)
    if not torch.isfinite(neg_scores).all():
        raise ValueError(
            "a sampled negative is an excluded (training) item for its user: "
            "the negatives file does not match this dataset"
        )
    candidates = torch.cat([scores.gather(1, positives.unsqueeze(1)), neg_scores], dim=1)
    first = torch.zeros(candidates.size(0), dtype=torch.long, device=candidates.device)
    return ranks_of_positives(candidates, first, tie_policy=tie_policy, tie_atol=tie_atol)


def expected_sampled_hits(scores, positives, n, k, tie_policy=DEFAULT_TIE_POLICY,
                          tie_atol=DEFAULT_TIE_ATOL):
    """
    [B] expected HR@k against n uniformly sampled negatives, given the
    full-catalog scores. The count of sampled negatives above the positive
    is Hypergeometric(pool, n_above, n); ties are counted at the weight
    the tie policy gives them.
    """
    from scipy.stats import hypergeom

    pos = scores.gather(1, positives.unsqueeze(1))
    finite = torch.isfinite(scores)
    diff = scores - pos
    greater = ((diff > tie_atol) & finite).sum(dim=1)
    tied = ((diff.abs() <= tie_atol) & finite).sum(dim=1) - 1
    pool = finite.sum(dim=1) - 1

    above = (greater.double() + TIE_WEIGHT[tie_policy] * tied.double()).round().long()
    above = torch.minimum(above, pool)
    p = hypergeom.cdf(k - 1, pool.cpu().numpy(), above.cpu().numpy(), n)
    return torch.as_tensor(np.nan_to_num(p, nan=1.0), dtype=torch.float64)


class SampledMetrics:
    """Accumulator for both protocols, over all users and the warm subset."""

    def __init__(self, n_small=N_SMALL, n_large=N_LARGE,
                 small_hr_ks=SMALL_HR_KS, small_ndcg_ks=SMALL_NDCG_KS,
                 large_hr_ks=LARGE_HR_KS, large_ndcg_ks=LARGE_NDCG_KS,
                 tie_policy=DEFAULT_TIE_POLICY, tie_atol=DEFAULT_TIE_ATOL):
        if n_small > n_large:
            raise ValueError("the small protocol must use a prefix of the large sample")
        self.n_small, self.n_large = n_small, n_large
        self.small = (tuple(small_hr_ks), tuple(small_ndcg_ks))
        self.large = (tuple(large_hr_ks), tuple(large_ndcg_ks))
        self.tie_policy, self.tie_atol = tie_policy, tie_atol
        self._sums = {"all": defaultdict(float), "warm": defaultdict(float)}
        self._n = {"all": 0, "warm": 0}
        self._expected = defaultdict(float)

    def name(self, n, metric, k):
        return f"S{n}_{metric}@{k}"

    @torch.no_grad()
    def update(self, scores, positives, negatives, warm_mask=None):
        if negatives.size(1) < self.n_large:
            raise ValueError(f"need {self.n_large} negatives per user, got {negatives.size(1)}")
        B = positives.numel()
        if warm_mask is None:
            warm_mask = torch.ones(B, dtype=torch.bool, device=positives.device)

        for n, (hr_ks, ndcg_ks) in ((self.n_small, self.small), (self.n_large, self.large)):
            ranks = sampled_ranks(scores, positives, negatives[:, :n],
                                  self.tie_policy, self.tie_atol)
            for group, sel in (("all", ranks), ("warm", ranks[warm_mask])):
                if sel.numel() == 0:
                    continue
                for k in hr_ks:
                    self._sums[group][self.name(n, "HR", k)] += hit_rate_at_k(sel, k).sum().item()
                for k in ndcg_ks:
                    self._sums[group][self.name(n, "NDCG", k)] += ndcg_at_k(sel, k).sum().item()

            # Analytic cross-check at each protocol's headline cutoff.
            k = max(hr_ks)
            self._expected[self.name(n, "HR", k)] += expected_sampled_hits(
                scores, positives, n, k, self.tie_policy, self.tie_atol).sum().item()

        self._n["all"] += B
        self._n["warm"] += int(warm_mask.sum().item())

    def compute(self):
        if self._n["all"] == 0:
            raise RuntimeError("compute() called before any update()")
        out = {k: v / self._n["all"] for k, v in self._sums["all"].items()}
        if self._n["warm"]:
            out.update({f"{k}_warm": v / self._n["warm"] for k, v in self._sums["warm"].items()})
        out["num_users_evaluated"] = self._n["all"]
        out["num_users_warm"] = self._n["warm"]
        out["tie_policy"] = self.tie_policy
        expected = {f"{k}_expected": v / self._n["all"] for k, v in self._expected.items()}
        return out, expected


def aggregate_view(sampled, n_small=N_SMALL, n_large=N_LARGE):
    """
    The sampled metrics under the plain names aggregate.py reads, so the
    existing tables and paired t-tests work on a sampled results root
    unchanged: HR@10/NDCG@10 from the small protocol, HR@100/NDCG@100
    from the large one. Each results file also keeps the explicit names.
    """
    view = {}
    for key, value in sampled.items():
        for prefix in (f"S{n_small}_", f"S{n_large}_"):
            if key.startswith(prefix):
                plain = key[len(prefix):]
                view.setdefault(plain, value)
    for key in ("num_users_evaluated", "num_users_warm", "tie_policy"):
        view[key] = sampled[key]
    view["protocol"] = "sampled"
    return view


# --------------------------------------------------------- one checkpoint

@torch.no_grad()
def evaluate_with_negatives(score_batch, dataset, device, item_vectors, negatives, config,
                            protocol=None):
    """
    One pass over every test user: full-catalog metrics (for the
    reproduction check) and sampled metrics, from the same score matrix.

    Mirrors evaluate.evaluate_split's test pass -- same users in the same
    order, same batch size, same exclusions, same warm mask, same tie
    settings -- so the full-catalog numbers are directly comparable with
    the ones stored at training time.
    """
    protocol = protocol or {}
    tie_policy = config.get("tie_policy", DEFAULT_TIE_POLICY)
    tie_atol = config.get("tie_atol", DEFAULT_TIE_ATOL)

    full = FullCatalogMetrics(dataset.num_items, item_vectors=item_vectors,
                              tie_policy=tie_policy, tie_atol=tie_atol)
    sampled = SampledMetrics(tie_policy=tie_policy, tie_atol=tie_atol, **protocol)

    ratings = dataset.get_test_data()
    batch_size = config.get("user_batch_size", 64)
    for start in range(0, len(ratings), batch_size):
        batch = ratings[start:start + batch_size]
        user_ids = torch.tensor([u for u, _ in batch], dtype=torch.long, device=device)
        positives = torch.tensor([i for _, i in batch], dtype=torch.long, device=device)

        scores = score_batch(user_ids)
        _apply_exclusions(scores, batch, dataset, "test", device)
        warm = _warm_mask(dataset, user_ids, positives, device)

        sampled.update(scores, positives, negatives[user_ids], warm_mask=warm)
        full.update(scores, positives, warm_mask=warm)

    sampled_metrics, expected = sampled.compute()
    return full.compute(), sampled_metrics, expected


def model_score_fn(model, dataset, device, rows, cols, config):
    """The exact scoring evaluate_split uses at test time."""
    model.eval()
    item_enc = encode_catalog(model, dataset, device, item_cols=cols,
                              item_chunk_size=config.get("item_encode_chunk", 8192))
    pair_chunk = config.get("pair_chunk", 262144)

    def score_batch(user_ids):
        user_enc = model.encode_users(rows[user_ids], user_ids)
        return model.score_encoded(user_enc, item_enc, pair_chunk=pair_chunk)

    return score_batch


def popularity_score_fn(dataset, device):
    """The same non-personalised floor evaluate_popularity uses."""
    popularity = dataset.item_interaction_counts.to(device).float()

    def score_batch(user_ids):
        return popularity.unsqueeze(0).expand(user_ids.size(0), -1).clone()

    return score_batch


def reproduction_check(recomputed, stored):
    """
    Compare recomputed full-catalog test metrics with the stored ones.

    HR is compared as a hit count, so "exact" means the same users were
    hits. One hit of difference is tolerated as a separate verdict: a
    ranking that lands exactly on a tie boundary can flip on an ulp of
    floating-point difference between two passes, and that should be
    visible without being called a failure.
    """
    n = recomputed.get("num_users_evaluated") or 0
    out = {"stored": {}, "recomputed": {}, "hit_differences": {}}
    worst_hits, worst_ndcg = 0, 0.0
    for key in ("HR@10", "HR@100"):
        if key in stored and key in recomputed and n:
            diff = int(round(abs(recomputed[key] - stored[key]) * n))
            out["hit_differences"][key] = diff
            worst_hits = max(worst_hits, diff)
        out["stored"][key] = stored.get(key)
        out["recomputed"][key] = recomputed.get(key)
    if "NDCG@10" in stored and "NDCG@10" in recomputed:
        worst_ndcg = abs(recomputed["NDCG@10"] - stored["NDCG@10"])
        out["stored"]["NDCG@10"] = stored["NDCG@10"]
        out["recomputed"]["NDCG@10"] = recomputed["NDCG@10"]
    out["ndcg10_abs_difference"] = worst_ndcg

    if stored.get("num_users_evaluated") not in (None, n):
        out["verdict"] = "FAILED"
        out["reason"] = (f"evaluated {n} users, stored result evaluated "
                         f"{stored.get('num_users_evaluated')}")
    elif worst_hits == 0 and worst_ndcg < 1e-6:
        out["verdict"] = "exact"
    elif worst_hits <= 1 and worst_ndcg < 2.0 / max(n, 1):
        out["verdict"] = "within_one_hit"
    else:
        out["verdict"] = "FAILED"
    return out