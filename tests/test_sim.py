from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import RandomDrafter

# isort: split
from bolt.models import DraftTransformer, to_vocab

# isort: split
from bolt.rl import draft_sequence, learn_draft
from bolt.sim import (
    PACK,
    PASSING,
    ROUNDS,
    SEATS,
    DraftFormat,
    compact_pack,
    late_replay_boundary,
    pools_to_counts,
    replay_late,
    run_tables,
)

N = 30


def one_pack() -> np.ndarray:
    pack = np.zeros((1, 15), np.int16)
    pack[0, :PACK] = np.arange(1, PACK + 1)  # cards 0..13, one each
    return pack


def draft(tables=3, seed=0, greedy=False):
    gen = torch.Generator().manual_seed(seed)
    return run_tables(
        one_pack(), tables, RandomDrafter(N, 1), RandomDrafter(N, 2), torch.device("cpu"), gen, seat0_greedy=greedy
    )


def test_every_seat_drafts_42_cards():
    pools, _ = draft()
    assert pools.shape == (3, SEATS, ROUNDS * PACK)
    assert ((pools > 0).sum(-1) == 42).all()


def test_no_card_is_created_or_lost():
    # Every pack is the same 14 cards, so each table must end with exactly 24 copies of each.
    pools, _ = draft()
    counts = pools_to_counts(pools, N).sum(1)  # (tables, cards)
    assert (counts[:, :PACK] == SEATS * ROUNDS).all()
    assert (counts[:, PACK:] == 0).all()


def test_seat_zero_log_lines_up_with_its_pool():
    pools, log = draft()
    actions = log["action"].reshape(3, ROUNDS * PACK)
    assert torch.equal(actions + 1, pools[:, 0].long())
    assert log["pool"].shape == (3 * 42, 42)
    first_pick_pack = log["pack"].reshape(3, 42, -1)[:, 0]
    assert ((first_pick_pack > 0).sum(-1) == PACK).all()


def test_same_seed_same_draft():
    a, _ = draft(seed=5, greedy=True)
    b, _ = draft(seed=5, greedy=True)
    assert torch.equal(a, b)


def test_frozen_tables_conserve_duplicate_cards_and_replay_in_any_order():
    opening = np.broadcast_to(one_pack(), (2, ROUNDS, SEATS, PACK + 1)).copy()
    opening[0, :, :, 0] = 2  # duplicate copies are selected one at a time
    opening[1, 1, :, 0] = 18

    def low(pool, pack, *_):
        return to_vocab(-pack / 5, pack, N)

    def high(pool, pack, *_):
        return to_vocab(pack / 5, pack, N)

    def run(order, actor, greedy, *, compact=False):
        return run_tables(
            None,
            len(order),
            actor,
            low,
            "cpu",
            None,
            seat0_greedy=greedy,
            opening=opening[order],
            table_seeds=[[20, 21][i] for i in order],
            trace_all=True,
            compact=compact,
        )

    pools, log = run([0, 1], low, False)
    reverse, replay = run([1, 0], low, False)
    single, _ = run([1], low, False)
    assert torch.equal(pools.flip(0), reverse)
    assert torch.equal(log["offers"].flip(0), replay["offers"])
    assert torch.equal(pools[1], single[0])
    compact_pools, compact_log = run([0, 1], low, False, compact=True)
    assert torch.equal(pools, compact_pools)
    assert torch.equal(log["offers"], compact_log["offers"])
    assert torch.equal(log["action"], compact_log["action"])
    # The recorded sampling scores are the padded actor's, so the learner need not rescore the rows.
    expected = low(log["pool"], log["pack"], log["pack_number"], log["pick_number"])
    torch.testing.assert_close(log["logits"], expected, atol=0, rtol=0)
    chosen = expected.log_softmax(1).gather(1, log["action"][:, None]).squeeze(1)
    torch.testing.assert_close(log["old_logp"], chosen, atol=0, rtol=0)
    torch.testing.assert_close(compact_log["logits"], expected, atol=1e-6, rtol=1e-5)
    assert "logits" not in run([0, 1], low, True)[1]
    assert (pools > 0).sum(-1).tolist() == [[42] * 8] * 2
    for i, table in enumerate(opening):
        source = np.bincount(table.flatten(), minlength=N + 1)
        used = np.bincount(pools[i].flatten().numpy(), minlength=N + 1)
        np.testing.assert_array_equal(source[1:], used[1:])

    a, trace_a = run([0, 1], low, True)
    b, trace_b = run([0, 1], high, True)
    for r, direction in enumerate(PASSING):
        k = r * PACK
        assert torch.equal(trace_a["offers"][:, k], trace_b["offers"][:, k])
        assert torch.equal(a[:, 1:, k], b[:, 1:, k])
        assert not torch.equal(
            trace_a["offers"][:, k + 1, direction % SEATS], trace_b["offers"][:, k + 1, direction % SEATS]
        )


def test_skip_forced_duplicate_picks_preserves_frozen_sampled_replay():
    opening = np.broadcast_to(one_pack(), (2, ROUNDS, SEATS, PACK + 1)).copy()
    opening[0, ..., :PACK] = 2
    opening[1, ..., 0] = 2

    class Policy:
        n_cards = N

        def __init__(self, skip):
            self.skip = skip

        def __call__(self, pool, pack, pn, pk):
            if self.skip:
                biggest = pack.amax(-1, keepdim=True)
                assert ((pack != 0) & (pack != biggest)).any(-1).all()
            return to_vocab(pack / 7, pack, N)

    def draft(order, skip):
        return run_tables(
            None,
            2,
            Policy(skip),
            Policy(skip),
            "cpu",
            None,
            opening=opening[order],
            table_seeds=[[91, 92][i] for i in order],
            trace_all=True,
            compact=True,
            skip_forced=skip,
        )

    pools, log = draft([0, 1], False)
    skipped, replay = draft([1, 0], True)
    assert torch.equal(pools, skipped.flip(0))
    assert torch.equal(log["offers"], replay["offers"].flip(0))
    for key in ("action", "pool", "pack", "pack_number", "pick_number"):
        assert torch.equal(log[key], replay[key].reshape(2, 42, *replay[key].shape[1:]).flip(0).flatten(0, 1))
    lp = replay["logits"].unflatten(0, (2, 42)).flip(0).flatten(0, 1).log_softmax(-1)
    torch.testing.assert_close(lp, log["logits"].log_softmax(-1), rtol=0, atol=0)
    assert skipped[1].eq(2).all()  # all 42 picks for every seat, one copy at a time


@pytest.mark.parametrize("width", (13, 14, 15))
def test_research_format_controls_offer_width_wheel_mask_and_pool_length(width):
    from bolt import rl

    layout = DraftFormat(width)
    pack = np.r_[np.repeat(1, width - 1), 2, 0]
    openings = np.broadcast_to(pack, (1, layout.rounds, layout.seats, width + 1)).copy()
    model = DraftTransformer(2, d=8, layers=1, heads=2, position_stride=15).eval()
    pools, log = run_tables(
        None, 1, model, model, "cpu", None, opening=openings, table_seeds=[23],
        compact=True, seat0_greedy=True, layout=layout,
    )  # fmt: skip
    assert pools.shape == (1, 8, width * 3) and (pools > 0).all()
    assert pools_to_counts(pools, 2).sum(1).tolist() == [[24 * (width - 1), 24]]
    offers = log["pack"].reshape(1, layout.positions, -1)
    actions = log["action"].reshape(1, -1)
    expected = torch.tensor(list(range(width, 0, -1)) * 3)
    assert torch.equal((offers[0] > 0).sum(-1), expected)
    with torch.no_grad():
        scores, _, _ = draft_sequence(model, offers, actions, layout=layout)
    assert torch.equal(scores.argmax(-1), actions)
    returned, passed = rl.history_targets("wheel", offers, actions, 2, layout=layout)
    assert passed[0, 0].sum() == width - 1 and returned[0, 0].sum() == width - 8
    assert not passed[0, width - 8 : width].any()
    assert late_replay_boundary(layout) == width * 3 - 8
    assert DraftTransformer(2, d=8, layers=1, heads=2).pos.weight.shape[0] == 42


def test_final_round_pick_seven_cannot_wheel_but_pick_six_can():
    packs = np.broadcast_to(one_pack(), (2, ROUNDS, SEATS, PACK + 1)).copy()

    def low(pool, pack, *_):
        return to_vocab(-1000.0 * pack, pack, N)

    def draft(prefix=None):
        return run_tables(
            None, 2, low, low, "cpu", None, seat0_greedy=True, opening=packs, table_seeds=[15, 15],
            trace_all=True, compact=True, forced_prefix=prefix,
        )  # fmt: skip

    _, baseline = draft()
    original = baseline["offers"][0, :, 0]
    picked = baseline["action"][:42]
    threshold = late_replay_boundary()
    assert threshold == 34  # pack 3, pick 7 (one-based)
    for step in (threshold - 1, threshold):
        valid = original[step][original[step] > 0].long() - 1
        alternatives = [int(valid.min()), int(valid.max())]
        prefix = torch.full((2, 42), -1)
        prefix[:, :step] = picked[:step]
        prefix[:, step] = torch.tensor(alternatives)
        pools, replay = draft(prefix)
        offers = replay["offers"][:, :, 0]
        assert torch.equal(offers[0, : step + 1], offers[1, : step + 1])
        if step == threshold - 1:
            assert not torch.equal(offers[0, -1], offers[1, -1])
        else:
            assert torch.equal(offers[0], offers[1])
            decoy = picked.clone()
            decoy[step:] = -1  # Later human selections are never consulted.
            replayed = replay_late(low, original, decoy, step, alternatives)
            torch.testing.assert_close(replayed[:, 0], pools[:, 0].long(), rtol=0, atol=0)


def test_recurrent_scores_replay_across_rounds_and_forced_picks():
    torch.manual_seed(12)
    actor = DraftTransformer(N, d=8, layers=1, heads=2).eval()
    actor.configure_history("prefix", width=8)
    opening = np.broadcast_to(one_pack(), (2, ROUNDS, SEATS, PACK + 1)).copy()
    opening[1, 0] = 2
    opening[1, 0, :, -1] = 0
    pools, log = run_tables(
        None, 2, actor, actor, "cpu", None, opening=opening, table_seeds=[8, 9], compact=True, skip_forced=True
    )
    offers, picks = log["pack"].reshape(2, 42, -1), log["action"].reshape(2, 42)
    with torch.no_grad():
        scores, _, _ = draft_sequence(actor, offers, picks)
    expected = log["logits"].reshape_as(scores).log_softmax(-1)
    torch.testing.assert_close(scores.log_softmax(-1), expected, atol=2e-6, rtol=1e-5)
    assert pools[1, 0, :14].tolist() == [2] * 14
    # An unpicked card from a past offer is information not contained in the current pool.
    altered = offers.clone()
    unused = (altered[0, 0] != picks[0, 0] + 1).nonzero()[0]
    altered[0, 0, unused] = 27
    with torch.no_grad():
        replay, _, _ = draft_sequence(actor, altered, picks)
    assert not torch.equal(scores[0, 1], replay[0, 1])
    torch.testing.assert_close(scores[1], replay[1], atol=0, rtol=0)
    # Changing a future offer cannot affect this decision.
    altered = offers.clone()
    altered[0, 24, 0] = 25
    with torch.no_grad():
        replay, _, _ = draft_sequence(actor, altered, picks)
    torch.testing.assert_close(scores[:, :24], replay[:, :24], atol=0, rtol=0)
    # The recurrent learner must recompute these same prefixes, even when a minibatch
    # is smaller than one draft and singleton actor rows are skipped.
    before = actor.history.weight_ih_l0.detach().clone()
    args = SimpleNamespace(epochs=1, minibatch=7, clip=0.2, kl=0.05, learner_layout="packed", skip_forced=True)
    ref = DraftTransformer(N, d=8, layers=1, heads=2).eval()
    learn_draft(actor, ref, torch.optim.SGD(actor.parameters(), lr=0.1), log, np.array([0.75, 0.25]), args, seed=8)
    assert not torch.equal(actor.history.weight_ih_l0, before)


def test_compact_token_scores_log_probabilities_and_gradients():
    torch.manual_seed(14)
    model = DraftTransformer(N, d=12, layers=1, heads=3).eval()
    pos = torch.tensor([1, 1])
    pick = torch.tensor([10, 10])
    pool = torch.zeros((2, 42), dtype=torch.int16)
    pool[:, :24] = torch.randint(1, N, (2, 24))
    pack = torch.tensor([[2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 4, 0, 0, 0], [0, 7, 0, 8, 0, 0, 0, 9, 0, 0, 0, 0, 8, 0, 0]])
    previous = None
    for compact in (False, True):
        model.zero_grad(set_to_none=True)
        logits = model(pool[:, :24] if compact else pool, compact_pack(pack, 4) if compact else pack, pos, pick)
        mask = logits.isfinite()
        lp = logits.log_softmax(1)[[0, 1], [1, 6]]
        lp.sum().backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        if previous is not None:
            expected_mask, expected_scores, expected_lp, expected_grads = previous
            assert torch.equal(mask, expected_mask)
            torch.testing.assert_close(logits[mask], expected_scores, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(lp, expected_lp, atol=1e-6, rtol=1e-5)
            for actual, expected in zip(gradients, expected_grads, strict=True):
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        previous = mask, logits[mask].detach(), lp.detach(), gradients
