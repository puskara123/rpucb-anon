"""Sampled-negative evaluation: sampling, ranking, and one end-to-end pass."""

import pytest
import torch

from src.evaluate import evaluate_split
from src.models.registry import build_model
from src.sampled_eval import (
    SampledMetrics,
    build_negatives,
    evaluate_with_negatives,
    expected_sampled_hits,
    model_score_fn,
    reproduction_check,
    sample_user_negatives,
    sampled_ranks,
)


def test_negatives_exclude_interactions_and_are_unique():
    excluded = {0, 3, 7}
    neg = sample_user_negatives(excluded, 50, 20, "toy", user=1)
    assert len(neg) == len(set(neg)) == 20
    assert not set(neg) & excluded


def test_negatives_are_deterministic_and_seed_dependent():
    a = sample_user_negatives({1}, 100, 30, "toy", user=5, seed=42)
    assert a == sample_user_negatives({1}, 100, 30, "toy", user=5, seed=42)
    assert a != sample_user_negatives({1}, 100, 30, "toy", user=5, seed=43)


def test_prefix_of_the_sample_is_uniform():
    """The 99-negative protocol is the prefix of the 999: it must be uniform too."""
    counts = torch.zeros(20)
    for u in range(3000):
        for i in sample_user_negatives({0}, 21, 10, "toy", user=u)[:3]:
            counts[i - 1] += 1
    expected = 3000 * 3 / 20
    assert (counts - expected).abs().max() < 0.2 * expected


def test_too_small_a_pool_raises():
    with pytest.raises(ValueError, match="eligible"):
        sample_user_negatives(set(range(15)), 20, 10, "toy", user=0)


def test_sampled_rank_and_excluded_negative():
    scores = torch.tensor([[0.9, 0.5, 0.1, 0.7, float("-inf")]])
    pos = torch.tensor([1])
    assert sampled_ranks(scores, pos, torch.tensor([[0, 2]])).item() == 2.0
    with pytest.raises(ValueError, match="excluded"):
        sampled_ranks(scores, pos, torch.tensor([[4, 2]]))


def test_analytic_expectation_matches_sampling():
    torch.manual_seed(0)
    scores = torch.randn(1, 2000)
    pos = torch.tensor([int(scores[0].argsort(descending=True)[150])])  # 150 items above it
    hits, trials = 0, 2000
    for t in range(trials):
        neg = torch.tensor([sample_user_negatives({pos.item()}, 2000, 99, "toy", user=t)])
        hits += int(sampled_ranks(scores, pos, neg).item() <= 10)
    expected = expected_sampled_hits(scores, pos, n=99, k=10).item()
    assert abs(hits / trials - expected) < 0.03


def test_end_to_end_reproduces_full_catalog_metrics(dataset, tiny_config):
    """The evaluator's full-catalog pass must equal evaluate_split's test pass."""
    config = tiny_config()
    test_item = {u: i for u, i in dataset.get_test_data()}
    train = {u: set(dataset.user_train_items.get(u, ())) | (
        {dataset.val_item[u]} if u in dataset.val_item else set()) for u in range(dataset.num_users)}
    n_large = min(dataset.num_items - len(train[u]) - 1 for u in range(dataset.num_users))
    negatives, _ = build_negatives(train, test_item, dataset.num_users, dataset.num_items,
                                   n_large, "synthetic")
    protocol = dict(n_small=3, n_large=n_large, small_hr_ks=(1, 2), small_ndcg_ks=(2,),
                    large_hr_ks=(3,), large_ndcg_ks=(3,))

    for key in ("deepcf_rpucb", "mind_rpucb", "dcm_rpucb_multi"):
        model = build_model(key, dataset, config).eval()
        stored = evaluate_split(model, dataset, "test", torch.device("cpu"), user_batch_size=4)
        rows, cols = dataset.interaction_rows, dataset.interaction_cols
        full, sampled, expected = evaluate_with_negatives(
            model_score_fn(model, dataset, torch.device("cpu"), rows, cols, {"user_batch_size": 4}),
            dataset, torch.device("cpu"), cols, torch.from_numpy(negatives).long(),
            {"user_batch_size": 4}, protocol=protocol)

        assert reproduction_check(full, stored)["verdict"] == "exact", key
        assert 0.0 <= sampled["S3_HR@2"] <= 1.0 and expected
        assert sampled["num_users_evaluated"] == len(test_item)