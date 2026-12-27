import numpy as np
import pytest
import torch

# isort: split
from bolt.evaluate import pick_from_scores

# isort: split
from bolt.models import DraftTransformer, OraclePoolMLP, PoolMLP, oracle_features, to_vocab

N = 30


def batch(b=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    pool = torch.zeros(b, 42, dtype=torch.int16)
    pool[:, :10] = torch.randint(1, N + 1, (b, 10), generator=g, dtype=torch.int16)
    pack = torch.zeros(b, 15, dtype=torch.int16)
    pack[:, :8] = torch.randint(1, N + 1, (b, 8), generator=g, dtype=torch.int16)
    pn = torch.ones(b, dtype=torch.int8)
    pk = torch.full((b,), 3, dtype=torch.int8)
    return pool, pack, pn, pk


def test_to_vocab_masks_cards_not_in_the_pack():
    pack = torch.tensor([[3, 5, 0]])
    out = to_vocab(torch.tensor([[1.0, 2.0, 9.0]]), pack, 6)
    assert out[0, 2] == 1.0 and out[0, 4] == 2.0  # card ids 2 and 4 (stored +1)
    assert torch.isinf(out[0, [0, 1, 3, 5]]).all()  # padding slot's 9.0 never leaks in


@pytest.mark.parametrize("cls", [PoolMLP, DraftTransformer])
def test_models_only_score_cards_in_the_pack(cls):
    torch.manual_seed(0)
    model = cls(N).eval()
    pool, pack, pn, pk = batch()
    with torch.no_grad():
        logits = model(pool, pack, pn, pk)
    assert logits.shape == (4, N)
    for row, p in zip(logits, pack, strict=True):
        in_pack = set((p[p > 0] - 1).tolist())
        finite = set(torch.isfinite(row).nonzero().flatten().tolist())
        assert finite == in_pack


def test_noncreature_oracle_snapshots_agree_with_or_without_null_stats():
    land = dict(
        name="Island",
        cmc=0,
        colors=[],
        mana_cost="",
        oracle_text="{T}: Add {U}.",
        type_line="Basic Land — Island",
        rarity="common",
    )
    sparse, explicit = oracle_features([land, dict(land, power=None, toughness=None)])
    torch.testing.assert_close(sparse, explicit)


def test_transfer_resets_local_ids_and_preserves_scores_on_permuted_cards():
    torch.manual_seed(17)
    facts = torch.randn(N, 5)
    source = OraclePoolMLP(facts)
    pool, pack, pn, pk = batch()
    expected = source(pool, pack, pn, pk)
    with torch.no_grad():
        source.card_bias.weight[1:].fill_(50)
    target = source.adapt(facts.flip(0))
    flipped = [torch.where(a == 0, 0, N + 1 - a) for a in (pool, pack)]
    actual = target.as_pool_mlp()(*flipped, pn, pk)
    torch.testing.assert_close(actual.flip(1), expected)


@pytest.mark.parametrize("oracle", [True, False])
def test_history_matches_sequential_drafting_with_duplicates(oracle):
    torch.manual_seed(9)
    model = OraclePoolMLP(torch.randn(N, 5)) if oracle else PoolMLP(N)
    picks = torch.randint(N, (2, 42))
    offers = torch.stack([picks + 1, picks + 1, (picks + 1) % N + 1], dim=-1).sort().values
    packs = torch.nn.functional.pad(offers, (0, 12))
    logits = model.history_logits(packs, picks)
    assert torch.isfinite(logits).sum(-1).eq(2).all()
    for pos in (0, 13, 14, 41):
        pn, pk = divmod(pos, 14)
        scores = model(picks[:, :pos] + 1, packs[:, pos], torch.tensor([pn]), torch.tensor([pk]))
        expected = scores.log_softmax(-1).gather(1, picks[:, pos, None])
        actual = logits[:, pos].log_softmax(-1).masked_fill(packs[:, pos] != picks[:, pos, None] + 1, -torch.inf)
        torch.testing.assert_close(actual.amax(1, keepdim=True), expected)


def test_transformer_treats_the_pool_as_a_set():
    torch.manual_seed(0)
    model = DraftTransformer(N).eval()
    pool, pack, pn, pk = batch()
    shuffled = pool[:, torch.randperm(42)]
    with torch.no_grad():
        a, b = model(pool, pack, pn, pk), model(shuffled, pack, pn, pk)
    assert torch.allclose(a[torch.isfinite(a)], b[torch.isfinite(b)], atol=1e-5)


def test_pick_from_scores_ignores_padding_and_takes_the_best_card():
    pack = np.array([[2, 4, 0], [1, 0, 0]])
    scores = np.array([0.0, 0.5, 0.1, 0.9, 5.0])  # card 4 (id+1 = 5) is best overall but not offered
    assert pick_from_scores(scores, pack).tolist() == [3, 0]
