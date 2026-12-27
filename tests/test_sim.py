import numpy as np
import torch
from conftest import RandomDrafter

from bolt.models import DraftTransformer, to_vocab
from bolt.sim import PACK, PASSING, ROUNDS, SEATS, compact_pack, pools_to_counts, run_tables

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
