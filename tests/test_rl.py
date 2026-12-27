import numpy as np
import torch

# isort: split
from bolt.judge import DeckJudge

# isort: split
from bolt.models import DraftTransformer

# isort: split
from bolt.rl import corrected_returns, history_targets, masked_kl, packed_draft_scorer

INF = float("-inf")


def test_round_packing_preserves_mixed_minibatch_masks_scores_and_gradients():
    torch.manual_seed(18)
    model = DraftTransformer(7, d=8, layers=1, heads=2).eval()
    log = {
        "pool": torch.zeros((5, 42), dtype=torch.int16),
        "pack": torch.zeros((5, 15), dtype=torch.int16),
        "pack_number": torch.tensor([0, 2, 1, 2, 0]),
        "pick_number": torch.tensor([0, 7, 12, 13, 3]),
    }
    for i, (rnd, pick) in enumerate(zip(log["pack_number"], log["pick_number"], strict=True)):
        log["pool"][i, : 14 * rnd + pick] = torch.randint(1, 8, (14 * rnd + pick,))
        log["pack"][i, torch.randperm(15)[: 14 - pick]] = torch.arange(14 - pick, dtype=torch.int16) % 3 + 1
    idx = torch.tensor([2, 0, 3, 1, 4])
    args = tuple(col[idx] for col in log.values())
    expected = model(*args)
    actual = packed_draft_scorer(log)(model, idx)
    mask = expected.isfinite()
    assert torch.equal(mask, actual.isfinite())
    torch.testing.assert_close(actual[mask], expected[mask], atol=1e-6, rtol=1e-5)
    expected_lp, actual_lp = expected.log_softmax(1)[:, 0], actual.log_softmax(1)[:, 0]
    torch.testing.assert_close(actual_lp, expected_lp, atol=1e-6, rtol=1e-5)
    expected_grads = torch.autograd.grad(expected_lp.sum(), tuple(model.parameters()))
    actual_grads = torch.autograd.grad(actual_lp.sum(), tuple(model.parameters()))
    for a, b in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)


def test_kl_is_zero_for_identical_policies():
    logits = torch.tensor([[1.0, 2.0, INF, 0.5]])
    assert masked_kl(logits, logits.clone()).item() == 0.0


def test_kl_matches_the_textbook_formula():
    a = torch.tensor([[1.0, 2.0, INF]])
    b = torch.tensor([[2.0, 0.0, INF]])
    p, q = torch.softmax(a[:, :2], 1), torch.softmax(b[:, :2], 1)
    expected = (p * (p.log() - q.log())).sum()
    assert torch.allclose(masked_kl(a, b), expected)


def test_kl_gradient_stays_finite_with_masked_cards():
    """Regression test: the first version produced NaN gradients here and hung the GPU."""
    logits = torch.tensor([[1.0, INF, 2.0, INF]], requires_grad=True)
    ref = torch.tensor([[0.5, INF, 1.0, INF]])
    masked_kl(logits * 1.5, ref).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_judge_win_rate_is_a_probability_and_ignores_pilot_skill():
    torch.manual_seed(0)
    judge = DeckJudge(20).eval()
    decks = torch.zeros(3, 20)
    decks[:, :10] = 2.0
    decks[1, 0] = 4.0
    wr = judge.win_rate(decks)
    assert ((wr > 0) & (wr < 1)).all()
    assert wr[0] == wr[2]  # same deck, same score: skill is held fixed inside win_rate


def test_known_inclusion_correction_is_unclipped_and_has_the_played_mean():
    from itertools import combinations

    predicted = np.array([0.9, 0.2, 0.1, 0.4])
    played = np.array([0.0, 1.0, 1.0, 1.0])
    checks = []
    for subset in combinations(range(4), 2):
        mask = np.isin(np.arange(4), subset)
        checks.append(corrected_returns(predicted, np.where(mask, played, np.nan), mask, 0.5))
    table = np.stack(checks)
    assert table.min() < 0 and table.max() > 1
    np.testing.assert_allclose(table.mean(0), played, atol=1e-15)
    assert table.mean(1).var() > 0  # a different inclusion set changes the batch estimate


def test_wheel_returns_respect_copies_missing_pairs_and_round_boundaries():
    offers = torch.zeros((1, 42, 15), dtype=torch.long)
    for pos in range(42):
        offers[0, pos, : 14 - pos % 14] = 1
    offers[0, 0, :2] = 2
    offers[0, 8, 0] = 2
    offers[0, 9, 0] = 3  # impossible returning card
    offers[0, 10, 0] = 0  # incomplete return
    picks = torch.zeros((1, 42), dtype=torch.long)
    picks[0, 0] = 1
    returned, passed = history_targets("wheel", offers, picks, 3)
    assert returned[0, 0].tolist() == [5, 1, 0] and passed[0, 0].tolist() == [12, 1, 0]
    assert not passed[0, 1:3].any() and not returned[0, 1:3].any()
    assert not passed[0, 6:14].any() and passed[0, 14, 0] == 13
    future, mask = history_targets("future", offers, picks, 3)
    assert future[0, 0, 0] == 13 + 12 + 11
    assert not mask[0, 11:14].any() and mask[0, 14].all()


def test_maindeck_auxiliary_masks_missing_labels_and_fits_complete_drafts():
    from train import run_draft_epoch

    torch.manual_seed(0)
    model = DraftTransformer(3, d=8, layers=1, heads=2)
    model.configure_history("prefix", width=4)
    aux = torch.nn.Linear(20, 3)
    packs = np.tile([1, 1, 2, 0], (2, 42, 1))
    picks = np.zeros((2, 42), dtype=np.int64)
    params = [*model.parameters(), *aux.parameters()]
    opt = torch.optim.Adam(params, lr=0.01)
    observed = torch.as_tensor(packs)
    pool = torch.ones((2, 42, 42), dtype=torch.long)
    target, exposure = history_targets(
        "maindeck",
        observed,
        torch.as_tensor(picks),
        3,
        pools=pool,
        decks=torch.tensor([[2, 0, 0], [4, 0, 0]]),
        labeled=torch.tensor([True, False]),
    )
    assert target[0, 0, 0] == 2
    assert not target[1].any() and not exposure[1].any()
    report = run_draft_epoch(
        model,
        aux,
        "maindeck",
        [(["known", "missing"], packs, picks)],
        opt,
        {"known": np.array([2, 0, 0])},
        float("inf"),
    )
    assert report["aux_exposures"] == sum(range(42))
    assert report["choices"] == 84 and torch.isfinite(model.history.weight_ih_l0.grad).all()


# ---------------------------------------------------------------- PPO

from bolt.rl import ppo_loss  # noqa: E402


def _batch(seed=0, n=6, cards=10):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, cards, generator=g)
    logits[:, 7:] = float("-inf")  # cards not in the pack
    act = torch.randint(0, 7, (n,), generator=g)
    adv = torch.randn(n, generator=g)
    return logits, act, adv


def test_ppo_matches_reinforce_before_the_policy_moves():
    logits, act, adv = _batch()
    ref = logits.clone()
    a = logits.clone().requires_grad_(True)
    old_lp = torch.log_softmax(logits, 1).gather(1, act[:, None]).squeeze(1)
    loss, _ = ppo_loss(a, ref, act, old_lp, adv, clip=0.2, kl_coef=0.0)
    loss.backward()
    b = logits.clone().requires_grad_(True)
    lp = torch.log_softmax(b, 1).gather(1, act[:, None]).squeeze(1)
    (-(adv * lp).mean()).backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-6)


def test_ppo_stops_pushing_a_pick_that_already_moved_too_far():
    logits, act, _ = _batch(1, n=1)
    adv = torch.ones(1)
    old_lp = torch.log_softmax(logits, 1).gather(1, act[:, None]).squeeze(1) - 1.0  # ratio e^1 > 1.2
    a = logits.clone().requires_grad_(True)
    loss, stats = ppo_loss(a, logits, act, old_lp, adv, clip=0.2, kl_coef=0.0)
    loss.backward()
    assert torch.count_nonzero(a.grad[:, :7]) == 0, "clipped: no gradient past 1 + clip"
    assert stats["clipped"] == 1.0


def test_ppo_gradient_stays_finite_with_masked_cards():
    logits, act, adv = _batch(2)
    a = logits.clone().requires_grad_(True)
    old_lp = torch.log_softmax(logits, 1).gather(1, act[:, None]).squeeze(1)
    loss, _ = ppo_loss(a, logits + 0.3, act, old_lp, adv, clip=0.2, kl_coef=0.05)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all()
