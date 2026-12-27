import gzip
import json
from csv import writer
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from train_builder import _strength_validation, supervised
from train_premier import frozen_builder

# isort: split
from bolt import builder_eval

# isort: split
from bolt.builder_data import freeze_builder, read_builder
from bolt.data import split_of
from bolt.deck_builder import DeckBuilder, legal_deck
from bolt.deck_strength import DeckStrength, OutcomeData, prediction_metrics, write_outcomes
from bolt.judge import DeckJudge
from bolt.play_arena import Catalog, fingerprint

# isort: split
from bolt.premier_data import file_digest, freeze, read_frozen

# isort: split
from bolt.builder_checkpoint import load, save
from bolt.cards import BASIC_OF, CardInfo
from bolt.premier import deck_ids


@pytest.fixture
def card_info():
    info = [
        {"name": x, "color": color, "rarity": "rare", "types": ["Sorcery"]}
        for x, color in [("Alpha, the Third", "W"), ("Beta", "U"), ("Gamma", "R"), ("Unsupported", "G")]
    ]
    info.append({"name": "Utility", "color": "", "rarity": "common", "types": ["Land"]})
    info.extend(
        {"name": name, "color": "", "rarity": "basic", "types": ["Land"], "produces": c} for c, name in BASIC_OF.items()
    )
    return CardInfo(info=info)


def _catalog(cards):
    return Catalog(tuple(cards.names), frozenset(name for name in cards.names if name != "Unsupported"))


def test_catalog_checkpoint_is_standalone_and_task_updates_do_not_leak(tmp_path, card_info):
    from bolt import models, premier

    cards = card_info
    catalog = _catalog(cards)
    torch.manual_seed(3)
    printed = torch.rand((cards.n, 5))
    exposures = torch.arange(1, cards.n + 1)
    train_labels = torch.stack((torch.stack((exposures, exposures // 2)), torch.stack((exposures, exposures // 3))))
    a, b = models.fit_card_vectors(printed, train_labels, shared=True, steps=8, seed=47)
    separate_a, separate_b = models.fit_card_vectors(printed, train_labels, shared=False, steps=8, seed=47)
    assert torch.equal(a, b) and not torch.equal(separate_a, separate_b)
    digest = models.encoding_digest(a, models.catalog_digest(cards.names)).hex()
    bundle = {"version": 1, "names": cards.names, "vectors": a, "digest": digest}
    builder = DeckBuilder(cards, d=8, layers=1, heads=2).eval()
    actor = models.DraftTransformer(cards.n).eval()
    models.use_card_vectors(builder, bundle, cards.names, padded=False)
    models.use_card_vectors(actor, bundle, cards.names, padded=True)
    actor.configure_history("prefix", 8)
    root = tmp_path / "drafter.pt"
    torch.save(actor.state_dict(), root)
    actor, actor_info = premier.load_draft_weights(root, cards.n, names=cards.names)
    build_path = tmp_path / "builder.pt"
    save(build_path, builder, "builder", cards, catalog, provenance={})
    builder, builder_info = load(build_path, "builder", cards, catalog)
    assert actor_info["config"]["encoder"] == builder_info["encoder"] == digest
    inputs = (torch.zeros((1, 42), dtype=torch.long), torch.tensor([[1, 2, 3]]), torch.tensor([0]), torch.tensor([0]))
    pools = np.zeros((1, cards.n), np.uint8)
    pools[0, :3] = (8, 6, 4)
    decks = builder.build(pools)
    assert legal_deck(decks[0], pools[0], cards)
    with torch.no_grad():
        scores = actor(*inputs, memory=torch.zeros((1, 8))).clone()
    actor_opt = torch.optim.SGD(actor.parameters(), lr=0.05)
    actor(*inputs, memory=torch.zeros((1, 8))).log_softmax(-1)[0, 1].neg().backward()
    actor_opt.step()
    np.testing.assert_array_equal(builder.build(pools), decks)
    with torch.no_grad():
        updated = actor(*inputs, memory=torch.zeros((1, 8))).clone()
    assert not torch.equal(updated, scores)
    before = builder.keep.weight.detach().clone()
    builder_opt = torch.optim.SGD(builder.parameters(), lr=0.05)
    builder.loss(pools, decks).backward()
    builder_opt.step()
    assert not torch.equal(builder.keep.weight, before)
    with torch.no_grad():
        torch.testing.assert_close(actor(*inputs, memory=torch.zeros((1, 8))), updated, rtol=0, atol=0)
    torch.testing.assert_close(actor.card.weight[1:], builder.card.weight, rtol=0, atol=0)
    with pytest.raises(ValueError, match="catalog mismatch"):
        premier.load_draft_weights(root, cards.n, names=list(reversed(cards.names)))
    state = torch.load(root, weights_only=True)
    state["card.weight"][1, 0] += 1
    torch.save(state, root)
    with pytest.raises(ValueError, match="digest or catalog mismatch"):
        premier.load_draft_weights(root, cards.n, names=cards.names)


def test_printed_schema_does_not_use_rules_prose_or_catalog_order(card_info):
    from bolt import cards

    oracle = [
        {
            "name": row["name"],
            "mana_cost": "{2/U}{X}",
            "type_line": "Creature — Cow",
            "cmc": 2,
            "rarity": "rare",
            "oracle_text": "Original",
            "power": "0",
            "toughness": "*",
            "keywords": ["Flying", "Ward"],
        }
        for row in card_info.info
    ]
    first = cards.printed_features(card_info, oracle)
    for row in oracle:
        row["oracle_text"] = "Different words. Same printed structured fields."
    second = cards.printed_features(card_info, oracle[::-1])
    np.testing.assert_array_equal(first, second)
    oracle[0]["mana_cost"] = "{U}{U}"
    assert not np.array_equal(cards.printed_features(card_info, oracle)[0], first[0])


def test_encoder_fitting_uses_only_the_frozen_training_split(tmp_path, card_info, monkeypatch):
    from train import premier_encoder

    # isort: split
    from bolt import builder_data, cards, play_arena, premier_data

    oracle = tmp_path / "printed.json"
    oracle.write_text(
        json.dumps(
            [{"name": row["name"], "cmc": 2, "type_line": "Sorcery", "rarity": "rare"} for row in card_info.info]
        )
    )

    def histories(split, batch, *, limit):
        assert split == "train"
        yield ["key"], np.array([[[1, 1, 2], [1, 2, 0]]]), np.array([[0, 1]])

    def batches(split, batch, *, limit):
        assert split == "train"
        pools = np.ones((1, card_info.n), dtype=np.uint8)
        yield pools, pools // 2

    monkeypatch.setattr(cards, "CardInfo", lambda: card_info)
    monkeypatch.setattr(play_arena.Catalog, "engine", lambda: _catalog(card_info))
    monkeypatch.setattr(
        premier_data,
        "read_frozen",
        lambda *_, **__: SimpleNamespace(manifest={"id": "frozen", "cards": card_info.names}, histories=histories),
    )
    monkeypatch.setattr(
        builder_data,
        "read_builder",
        lambda *_: SimpleNamespace(manifest={"id": "builds", "premier": "frozen"}, batches=batches),
    )
    args = SimpleNamespace(
        premier="draft", builder_data="build", fixture=True, draft_limit=1, draft_batch=1, oracle=oracle,
        out=tmp_path / "out", encoder_layout="shared", budget_seconds=20, encoder_steps=3, seed=8, threads=1,
    )  # fmt: skip
    premier_encoder(args)
    report = json.loads((args.out / "report.json").read_text())
    assert report["artifacts"]["drafter"] == report["artifacts"]["builder"]
    assert report["provenance"]["premier"] == "frozen"
    artifact = torch.load(args.out / "drafter.pt", weights_only=True)
    assert artifact["vectors"].shape == (card_info.n, 64) and artifact["names"] == card_info.names


def _keys(split, n):
    return [f"draft{i}" for i in range(1000) if split_of(f"draft{i}") == split][:n]


def _csv(path, header, rows):
    with gzip.open(path, "wt", newline="") as f:
        w = writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_join_complete_histories_by_first_game_and_train_one_fixture_epoch(tmp_path, card_info, monkeypatch):
    cards = card_info
    catalog = _catalog(cards)
    monkeypatch.setattr("bolt.premier_data.CHUNK", 9)
    monkeypatch.setattr("bolt.builder_data.SHARD", 1)
    picks, games, target = [], [], {}
    plains = cards.basic_id["W"]
    date = "2024-12-01"

    def history(key, size, rank):
        for i in range(size):
            rnd, pick = divmod(i, 14)
            packs = [14 - pick] + [0] * (cards.n - 1)
            pool = [i] + [0] * (cards.n - 1)
            picks.append((key, date, rank, rnd, pick, cards.names[0], *packs, *pool))

    def game(key, rank, match, first, count, basics, beta=0, unknown=0, unsupported=0):
        deck = [0] * cards.n
        deck[0], deck[1], deck[3], deck[plains] = count, beta, unsupported, basics
        games.append((key, date, rank, match, first, "W", "", *deck, unknown))

    for i, split in enumerate(("train", "val", "test")):
        good, mythic, later, conflict, dup, over, outside, incomplete, negative, unsupported = _keys(split, 10)
        target[split] = good
        for key in (good, mythic, later, conflict, dup, over, outside, negative, unsupported):
            history(key, 42, "gold" if key != mythic else "mythic")
        history(incomplete, 41, "gold")
        game(good, "gold", 2, 1, 1, 39)
        game(good, "gold", 1, 1, 19 + i, 21 - i)
        game(good, "gold", 1, 1, 19 + i, 21 - i)
        game(mythic, "mythic", 1, 1, 8 + i, 35)
        game(later, "diamond", 1, 2, 14, 26)
        game(conflict, "gold", 1, 1, 15, 25)
        game(conflict, "gold", 1, 1, 14, 26)
        game(dup, "platinum", 1, 1, 16, 24)
        game(over, "silver", 1, 1, 18, 21, beta=1)
        game(outside, "silver", 1, 1, 18, 21, unknown=1)
        game(negative, "gold", 1, 1, -1, 41)
        game(unsupported, "gold", 1, 1, 18, 21, unsupported=1)
        game(incomplete, "gold", 1, 1, 11, 29)
    raw_p = _csv(
        tmp_path / "picks.csv.gz",
        [
            "draft_id",
            "draft_time",
            "rank",
            "pack_number",
            "pick_number",
            "pick",
            *(f"pack_card_{c}" for c in cards.names),
            *(f"pool_{c}" for c in cards.names),
        ],
        picks,
    )
    raw_g = _csv(
        tmp_path / "games.csv.gz",
        [
            "draft_id",
            "draft_time",
            "rank",
            "match_number",
            "game_number",
            "main_colors",
            "splash_colors",
            *(f"deck_{c}" for c in cards.names),
            "deck_Other",
        ],
        games[::2] + games[1::2],
    )
    premier_path = tmp_path / "premier"
    freeze(
        premier_path,
        raw_p,
        raw_g,
        cards.names,
        catalog,
        scope="fixture",
        tables=2,
        deals=1,
        excluded_ids=[target["test"]],
    )
    frozen = read_frozen(premier_path, catalog)
    path = tmp_path / "builder"
    manifest = freeze_builder(path, frozen, raw_g, cards, catalog)
    assert manifest["ranks"] == {"train": {"gold": 1}, "val": {"gold": 1}, "test": {}}
    assert manifest["counts"]["train"] == {
        "complete": 9,
        "missing_first_game": 1,
        "conflicting_first_game": 1,
        "not_40_cards": 1,
        "pool_mismatch": 1,
        "illegal_or_unsupported": 3,
        "cross_split_exact_deck": 1,
        "retained": 1,
    }
    assert sum(next(iter(frozen.field("train").values())).count(c) for c in range(cards.n)) == 43
    data = read_builder(path, cards, catalog)
    for i, split in enumerate(("train", "val")):
        [(ids, pool, main)] = data.batches(split, 1, with_ids=True)
        assert ids.tolist() == [target[split]]
        assert pool[0, 0] == 42 and pool.sum() == 42
        assert main[0, 0] == 19 + i and main[0, plains] == 21 - i
    assert not list(data.batches("test", 1))

    config = SimpleNamespace(data=path, out=tmp_path / "deck.pt", epochs=1, limit=1, batch=1, lr=1e-3, seed=1)
    supervised(config, cards, catalog)
    model, meta = load(config.out, "builder", cards, catalog)
    assert meta["provenance"]["dataset"] == manifest["id"]
    report = builder_eval.offline_report(data.batches("val", 1), model.build, cards)
    assert report["pools"] == 1 and report["legality"] == 1.0
    assert report["inference_ms_per_deck"] > 0 and report["peak_tree_rss_mib"] > 0
    with pytest.raises(ValueError, match="incompatible checkpoint kind"):
        load(config.out, "strength", cards, catalog)
    with (path / manifest["arrays"]["val"][0]["file"]).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed builder shard"):
        list(data.batches("val", 1))


def test_decoding_keeps_copies_splashes_utility_and_variable_lands(card_info):
    cards = card_info
    model = DeckBuilder(cards, d=8, heads=2, layers=1, dropout=0).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.keep.bias[0] = 30
        model.lands.bias[20] = 2000
    pool = np.array([18, 6, 8, 4, 6, 0, 0, 0, 0, 0])
    allowed = np.array([c != "Unsupported" for c in cards.names])
    normal = model.build(np.stack((pool, np.zeros_like(pool))), allowed=allowed)
    assert normal[0, :3].min() > 0 and normal[0, 4] == 6 and normal[0, 3] == 0
    assert normal[0, cards.land].sum() == 20 and normal[1, cards.land].sum() == 40
    assert all(legal_deck(d, p, cards, allowed=allowed) for d, p in zip(normal, (pool, pool * 0), strict=True))
    with torch.no_grad():
        model.lands.bias.zero_()
        model.lands.bias[23] = 2000
    assert model.build(pool[None], allowed=allowed)[0, cards.land].sum() == 23
    assert not legal_deck(normal[0].astype(float) + 0.1, pool, cards)
    assert not legal_deck(normal[0], pool * 0, cards)
    loss = model.loss(np.stack((pool, pool * 0)), normal)
    loss.backward()
    assert torch.isfinite(loss) and model.keep.bias.grad.abs().sum() > 0
    assert model.basics.bias.grad.abs().sum() > 0 and model.lands.bias.grad.abs().sum() > 0


def test_set_encoder_is_invariant_to_catalog_token_order(card_info):
    cards = card_info
    order = np.arange(cards.n)[::-1].copy()
    permuted = CardInfo(info=[cards.info[i] for i in order])
    model = DeckBuilder(cards, d=8, heads=2, layers=1, dropout=0).eval()
    reordered = DeckBuilder(permuted, **model.config).eval()
    state = model.state_dict()
    state["card.weight"] = state["card.weight"][order]
    reordered.load_state_dict(state)
    pool = torch.tensor([[9, 6, 8, 4, 1, 1, 0, 0, 0, 0], [2, 0, 3, 0, 8, 0, 0, 0, 0, 1]])
    with torch.inference_mode():
        ids, count, keep, basic, land = model(pool)
        rids, rcount, rkeep, rbasic, rland = reordered(pool[:, order])
    torch.testing.assert_close(rbasic, basic)
    torch.testing.assert_close(rland, land)
    remapped = torch.from_numpy(order)[rids]
    for i in range(len(pool)):
        a, b = count[i] > 0, rcount[i] > 0
        assert set(ids[i, a].tolist()) == set(remapped[i, b].tolist())
        torch.testing.assert_close(keep[i, a], rkeep[i, b][remapped[i, b].argsort()])


def test_search_retains_control_and_exploration_and_improves_by_legal_swap(card_info):
    cards = card_info
    torch.manual_seed(123)
    model = DeckBuilder(cards, d=8, heads=2, layers=1, dropout=0).eval()
    pool = np.array([18, 6, 8, 0, 6, 0, 0, 0, 0, 0])
    control = np.zeros(cards.n, dtype=np.uint8)
    control[2], control[cards.basic_id["W"]] = 8, 32
    baseline = model.candidates(pool, incumbent=control, seed=12)
    target = cards.basic_id["R"]

    def rank(deck):
        return deck[:, target].astype(float)

    improved = model.candidates(pool, incumbent=control, scorer=rank, seed=12, steps=2)
    replay = model.candidates(pool, incumbent=control, scorer=rank, seed=12, steps=2)
    assert all(np.array_equal(improved[k], d) for k, d in replay.items())
    assert np.array_equal(improved["incumbent"], control)
    assert np.array_equal(improved["exploration"], baseline["exploration"])
    assert len(improved) == len({d.tobytes() for d in improved.values()}) == 4
    assert all(legal_deck(d, pool, cards) for d in improved.values())
    assert improved["learned"][target] > baseline["learned"][target]


def test_outcome_pipeline_uses_physical_seats_split_and_pilot(tmp_path, card_info):
    cards = card_info
    catalog = _catalog(cards)
    first, opponent = _keys("train", 2)
    pool, decks = np.zeros((1, cards.n), dtype=np.uint8), np.zeros((1, cards.n), dtype=np.uint8)
    pool[0, 0] = 42
    decks[0, 0], decks[0, cards.basic_id["W"]] = 22, 18
    entries = {first: deck_ids(decks[0]), opponent: (cards.basic_id["U"],) * 41}
    data = SimpleNamespace(batches=lambda *_, **__: [(np.array([first]), pool, decks)])
    protocol = {"pilot": "fixture-pilot"}

    def play(jobs):
        return [{"result": f"p{job[3]}"} if job[3] == 0 else {"result": "move_cap"} for job in jobs]

    batches = builder_eval.outcome_batches(
        data,
        "train",
        entries,
        None,
        cards,
        allowed=None,
        scorer=None,
        play=play,
        identity=protocol,
        cache=None,
        deals=2,
        seed=42,
        pool_batch=1,
        game_batch=8,
        limit=1,
    )
    path = tmp_path / "outcomes"
    written = write_outcomes(
        path,
        cards,
        catalog,
        split="train",
        source={"premier": "fixture", "scope": "fixture"},
        pilot=protocol,
        batches=batches,
    )
    assert written["outcomes"] == {"p0": 2, "move_cap": 2}
    assert written["pilot_id"] == fingerprint(protocol)
    loaded = OutcomeData(path, cards, catalog)
    [(a, b, start, won, kind)] = loaded.batches(2)
    assert ((a.sum(1) + b.sum(1)) == 81).all()
    assert ((a.sum(1) == 40) ^ (b.sum(1) == 40)).all()
    assert start.tolist() == [0, 0] and won.tolist() == [True, True] and kind.tolist() == ["human", "human"]
    scorer = DeckStrength(cards.n, [written["pilot_id"]], d=8)
    with torch.no_grad():
        scorer.play_advantage.fill_(0.5)
    ta, tb, tf = (torch.as_tensor(x) for x in (a, b, start))
    torch.testing.assert_close(scorer(ta, tb, tf, 0), -scorer(tb, ta, 1 - tf, 0))
    loss, metrics = _strength_validation(scorer, DeckJudge(cards.n).eval(), [loaded], [written["pilot_id"]], 2)
    assert loss > 0 and metrics["human"]["old_judge"]["games"] == 2
    assert prediction_metrics([0, 1, 1, 2], [0, 1, 0, 1])["auc"] == 0.875
    with pytest.raises(ValueError, match="only contain training or development"):
        write_outcomes(tmp_path / "test", cards, catalog, split="test", source={}, pilot=protocol, batches=[])


def test_paired_builder_uses_identical_pool_field_and_starts(card_info):
    cards = card_info
    deck = np.zeros(cards.n, dtype=np.uint8)
    deck[0], deck[cards.basic_id["W"]] = 23, 17
    tables = [{"id": f"t{i}", "seed": i, "sources": [f"draft{i}"], "deals": ["o"]} for i in range(2)]
    records = {t["id"]: {"table": t["id"], "pools": [[1] * 42] * 8, "deck_counts": deck.tolist()} for t in tables}
    model = DeckBuilder(cards, d=8, heads=2, layers=1, dropout=0).eval()

    def rank(decks):
        return -(np.abs(decks.astype(int) - deck)).sum(1)

    def play(jobs):
        return [{"result": "turn_cap"} if job[3] == 0 else {"result": "p1"} for job in jobs]

    report, played = builder_eval.paired_report(
        tables, {"o": (1,) * 40}, records, model, cards, scorer=rank, play=play, identity="fixture"
    )
    assert report["selected"] == {"incumbent": 2}
    assert report["scores"]["challenger"]["gain_bounds"] == [0.0, 0.0]
    assert report["scores"]["exploration"]["gain_bounds"] == [-0.5, 0.5]
    for control, candidate in zip(played["incumbent"], played["exploration"], strict=True):
        assert control["seat"] == candidate["seat"] and control["on_play"] == candidate["on_play"]
        assert control["jobs"][0][2:] == candidate["jobs"][0][2:]
        assert control["jobs"][0][1 - control["seat"]] == candidate["jobs"][0][1 - control["seat"]]


def test_frozen_builder_requires_matching_robust_reports_and_replays_pools(tmp_path, card_info):
    cards = card_info
    catalog = _catalog(cards)
    path, benchmark = tmp_path / "builder.pt", tmp_path / "baseline.json"
    benchmark.write_text("{}")
    model = DeckBuilder(cards, d=8, heads=2, layers=1, dropout=0).eval()
    source = {"premier": "freeze", "scope": "benchmark"}
    save(path, model, "builder", cards, catalog, provenance=source)
    _, builder_id = load(path, "builder", cards, catalog)
    smart = {"name": "smart-1x2", "engine": {"binary_sha256": "engine"}, "max_turns": 200, "max_moves": 20000}
    identity = source | {
        "split": "val",
        "baseline_sha256": file_digest(benchmark),
        "builder": builder_id,
        "strength": None,
        "game": smart,
        "seed": 42,
        "refinement_steps": 1,
        "code": builder_eval.builder_code_identity(),
    }
    score = {"development_gain_supported": True, "gain_bounds": [0.05, 0.05], "engine_errors": 0}
    paths = tmp_path / "smart.json", tmp_path / "raw.json"
    args = SimpleNamespace(builder=path, builder_reports=paths, builder_strength=None)

    def report(out, game, *, gain=score, pool_digest="pools"):
        out.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "identity": identity | {"game": game},
                    "drafters": {"bot_ppo": {"cached_pools_sha256": pool_digest, "scores": {"challenger": gain}}},
                }
            )
        )

    raw = smart | {"name": "raw"}
    report(paths[0], smart)
    report(paths[1], raw, gain=score | {"gain_bounds": [-0.01, 0.1]})
    with pytest.raises(ValueError, match="retain the greedy builder"):
        frozen_builder(args, cards, catalog, "freeze", benchmark, "bot_ppo", None, smart)
    report(paths[1], raw, pool_digest="other")
    with pytest.raises(ValueError, match="matching completed"):
        frozen_builder(args, cards, catalog, "freeze", benchmark, "bot_ppo", None, smart)
    report(paths[1], raw)
    build, pinned = frozen_builder(args, cards, catalog, "freeze", benchmark, "bot_ppo", None, smart)
    pools = torch.ones((2, 8, 42), dtype=torch.int16)
    pools[1, 0, :12] = 2
    counts = np.zeros((2, cards.n), dtype=int)
    counts[0, 0], counts[1, 0], counts[1, 1] = 42, 30, 12
    expected = model.build(counts, allowed=builder_eval.playable_mask(cards, catalog))
    np.testing.assert_array_equal(build(pools, [{"id": "a"}, {"id": "b"}]), expected)
    assert pinned["sensitivity_report"] == file_digest(paths[1])
