import copy
import csv
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import train_premier as trainer
from eval_premier import engine_watch, pilot_runner
from train_premier import (
    PROVENANCE,
    budget_action,
    changed_keys,
    checkpoint_dir_for,
    clear_decline,
    save_checkpoint,
    training_rewards,
)

# isort: split
from bolt import rl

# isort: split
from bolt.data import ROOT, split_of
from bolt.play_arena import Catalog

# isort: split
from bolt.premier_data import draft_histories, freeze, read_frozen, schedule_tables

# isort: split
from bolt.models import DraftTransformer

# isort: split
from bolt.premier import Cache, EngineGameError, paired_legs, play_legs, score

CARDS = ("Alpha, the First", "Beta")


def csv_gz(path, header, rows):
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_pick_study_checks_set_and_omits_test_drafts(tmp_path):
    keys = {split_of(str(i)): str(i) for i in range(100)}
    header = [
        "expansion",
        "event_type",
        "draft_id",
        "draft_time",
        "rank",
        "pack_number",
        "pick_number",
        "pick",
        "pack_card_Beta",
        "pool_Beta",
    ]
    rows = [
        ("DFT", "PremierDraft", key, "2025", "gold", i // 14, i % 14, "Beta", 14 - i % 14, i)
        for key in keys.values()
        for i in range(42)
    ]
    path = csv_gz(tmp_path / "draft.csv.gz", header, rows)
    cards, histories, info = draft_histories(path, "DFT", len(rows))
    assert cards == ["Beta"]
    assert set(histories) == {"train", "val"}
    assert info["counts"]["test"]["complete"] == 0
    assert histories["val"][0][0, 13].tolist() == [1] + [0] * 14
    with pytest.raises(ValueError, match="unexpected format"):
        draft_histories(path, "FDN", len(rows))


def test_short_boosters_keep_round_alignment_and_never_add_a_phantom_pick(tmp_path):
    from train import _decisions, _sample

    # isort: split
    from bolt.models import PoolMLP

    keys = {split_of(str(i)): str(i) for i in range(100)}
    header = [
        "expansion",
        "event_type",
        "draft_id",
        "draft_time",
        "rank",
        "pack_number",
        "pick_number",
        "pick",
        "pack_card_A",
        "pack_card_B",
        "pool_A",
        "pool_B",
    ]
    rows = [
        ("EOE", "PremierDraft", key, "2025", "gold", i // 13, i % 13, "A", 1, 12 - i % 13, i, 0)
        for key in keys.values()
        for i in range(39)
    ]
    path = csv_gz(tmp_path / "short.csv.gz", header, rows)
    _, histories, _ = draft_histories(path, "EOE", len(rows))
    packs, picks = _sample(histories["train"], 1, np.random.default_rng(0), offset=3)
    assert picks[0, 12:15].tolist() == [3, -1, 3]
    model = PoolMLP(5)
    loss, _, free = _decisions(model, packs, picks)
    assert free.sum() == 36
    assert loss[0, 13::14].eq(0).all()
    expected = model(torch.full((1, 13), 4), packs[:, 14], torch.tensor([1]), torch.tensor([0]))
    torch.testing.assert_close(loss[0, 14], -expected.log_softmax(1)[0, 3])
    loss.sum().backward()
    assert model.pool_emb.weight.grad[0].eq(0).all()


def test_raw_17lands_histories_and_first_decks(tmp_path, monkeypatch):
    # Exercise a complete history that crosses multiple streaming chunks.
    monkeypatch.setattr("bolt.premier_data.CHUNK", 5)
    keys = {s: [str(i) for i in range(300) if split_of(str(i)) == s][:6] for s in ("train", "val", "test")}
    draft, games = [], []
    for part, (a, b, c, d, e, f) in keys.items():
        for i in range(42):
            pack, pick = divmod(i, 14)
            draft.append((a, "2024-12-01", "mythic", pack, pick, CARDS[0], 14 - pick, 0, i, 0))
        draft.extend(
            [
                (b, "2024-12-01", "gold", 0, 0, "Beta", 1, 13, 0, 0),
                (b, "2024-12-01", "gold", 0, 1, "Beta", 1, 12, 0, 1),
            ]
        )
        unique = {"train": 4, "val": 5, "test": 6}[part]
        games.extend(
            [
                (a, "2024-12-01", "mythic", 2, 1, "U", "", 0, 40, 0),
                (a, "2024-12-01", "mythic", 1, 1, "U", "W", 37, unique, 0),
                (b, "2024-12-01", "mythic", 1, 1, "W", "", 40, 0, 0),  # leaks across splits
                (c, "2024-12-01", "mythic", 2, 1, "U", "", 0, 40, 0),  # never substitute later game
                (d, "2024-12-01", "mythic", 1, 1, "U", "", 2, 38, 0),
                (d, "2024-12-01", "mythic", 1, 1, "U", "", 1, 39, 0),
                (e, "2024-12-01", "diamond", 1, 1, "U", "", 0, 40, 0),
                (e, "2024-12-01", "mythic", 1, 2, "U", "", 0, 40, 0),
                (f, "2024-12-01", "mythic", 1, 1, "U", "", 0, 39, 1),
            ]
        )
    picks = csv_gz(
        tmp_path / "picks.csv.gz",
        [
            "draft_id",
            "draft_time",
            "rank",
            "pack_number",
            "pick_number",
            "pick",
            *(f"pack_card_{n}" for n in CARDS),
            *(f"pool_{n}" for n in CARDS),
        ],
        draft,
    )
    game_data = csv_gz(
        tmp_path / "games.csv.gz",
        [
            "draft_id",
            "draft_time",
            "rank",
            "match_number",
            "game_number",
            "main_colors",
            "splash_colors",
            *(f"deck_{n}" for n in (*CARDS, "Else")),
        ],
        games[::2] + games[1::2],  # a draft's games need not be contiguous
    )
    out = tmp_path / "panel"
    cat = Catalog(CARDS, frozenset(CARDS))
    m = freeze(out, picks, game_data, CARDS, cat, tables=2, deals=1, scope="fixture")
    f = read_frozen(out, cat)
    with pytest.raises(ValueError, match="benchmark requires"):
        read_frozen(out, cat, benchmark=True)
    with pytest.raises(ValueError, match="incompatible"):
        read_frozen(out, Catalog(CARDS, frozenset(CARDS[:1])))
    assert f.packs("train").tolist() == [[1] * 14 + [0]] * 3 + [[1] + [2] * 13 + [0]]
    assert f.field("train") == {keys["train"][0]: (0,) * 37 + (1,) * 4}
    # Development does not require the unopened test archive. An actual run verifies it on claim.
    archive = out / m["arrays"]["test"]["file"]
    archive.rename(archive.with_suffix(".sealed"))
    unopened = read_frozen(out, cat)
    with pytest.raises(FileNotFoundError):
        unopened.confirmation_panel("fixed", 30, 1, 42, output=tmp_path / "confirmation")
    with pytest.raises(ValueError, match="require a sealed"):
        unopened.field("test")
    d, g = m["counts"]["draft"]["train"], m["counts"]["field"]["val"]
    assert d == dict(rows=44, drafts=2, opening_packs=4, complete=1, incomplete_or_invalid_offer=1)
    # Appended sets do not change the playable FDN registry used by the frozen inputs.
    extended = Catalog(CARDS, cat.supported, (*(("FDN", name, True) for name in CARDS), ("TDM", "Test Card", True)))
    assert read_frozen(out, extended).manifest == m
    with pytest.raises(ValueError, match="incompatible Premier manifest"):
        read_frozen(out, Catalog(CARDS, frozenset(CARDS[:1])))
    assert g == dict(
        rows=9,
        drafts=6,
        retained=1,
        cross_split_exact_deck=1,
        missing_first_game=1,
        conflicting_first_game=1,
        not_initial_mythic=1,
        illegal_or_unsupported=1,
    )
    assert m["counts"]["field_by_color"]["val"]["U+W"] == {"retained": 1}
    with np.load(out / m["arrays"]["train"]["history"][0]["file"]) as h:
        assert h["ids"].tolist() == keys["train"][:1]
        assert h["packs"][0, 13].tolist() == [1] + [0] * 14
        assert h["picks"][0].tolist() == [0] * 42
        assert h["ranks"][0, -1] == "mythic"
    with (out / "val.npz").open("ab") as fh:
        fh.write(b"changed")
    with pytest.raises(ValueError, match="changed Premier array"):
        read_frozen(out, cat)


def test_cross_set_transfer_freezes_formats_and_reports_unseen_choices(tmp_path, monkeypatch):
    import train

    # isort: split
    from bolt import premier_data, sim

    keys = {s: [str(i) for i in range(100) if split_of(str(i)) == s][:2] for s in ("train", "val", "test")}
    outputs = {}
    for code, width in (("FDN", 14), ("TDM", 15), ("EOE", 13)):
        cs = ("Reprint", f"{code} native")
        header = ["draft_id", "draft_time", "rank", "pack_number", "pick_number", "pick", "expansion", "event_type",
                  *(f"pack_card_{name}" for name in cs), *(f"pool_{name}" for name in cs)]  # fmt: skip
        rows = [
            (
                key,
                "2024-12-01",
                "mythic",
                r,
                p,
                cs[0],
                code,
                "PremierDraft",
                width - p - ((p + j + 1) % 2 if p < width - 1 else 0),
                (p + j + 1) % 2 if p < width - 1 else 0,
                r * width + p,
                0,
            )
            for part in keys.values()
            for j, key in enumerate(part)
            for r in range(3)
            for p in range(width)
        ]
        source = csv_gz(tmp_path / f"{code}.csv.gz", header, rows)
        oracle = tmp_path / f"{code}.json"
        oracle.write_text(
            json.dumps(
                [{"name": name, "cmc": 1 + i, "type_line": "Sorcery", "rarity": "rare"} for i, name in enumerate(cs)]
            )
        )
        outputs[code] = tmp_path / code
        result = premier_data.freeze_transfer(outputs[code], source, oracle, code, sim.DraftFormat(width))
        assert result["counts"]["train"]["complete"] == 2
        assert result["layout"]["picks"] == width
    target = premier_data.read_transfer(outputs["EOE"], splits=("val",))
    with pytest.raises(ValueError, match="only opens"):
        next(target.histories("test", 1))
    args = SimpleNamespace(
        transfer_sources=[outputs["FDN"], outputs["TDM"]], transfer_target=outputs["EOE"],
        transfer_retention=None, transfer_features="printed", budget_seconds=30, draft_batch=1, threads=1,
        seed=3, lr=0.001, transfer_picks=44, dev_limit=2, adapt_drafts=[1, 2], transfer_correction=True,
        transfer_save_every=1e-9, resume_transfer=False, out=tmp_path / "report.json", checkpoint=tmp_path / "zero-shot.pt",
    )  # fmt: skip
    train.transfer_experiment(args)
    report = json.loads(args.out.read_text())
    assert report["status"] == "complete" and report["identity"]["outcome"] == "pick prediction only"
    assert [item["picks"] for item in report["training"]] == [22, 22]
    assert report["zero_shot"]["all"]["picks"] == report["zero_shot"]["reprints"]["picks"] == 36
    assert report["zero_shot"]["unseen"]["picks"] == 0
    assert [item["drafts"] for item in report["adaptation"]] == [1, 2]
    before = torch.load(args.checkpoint, weights_only=True)
    after = torch.load(tmp_path / "zero-shot-adapted.pt", weights_only=True)
    assert not before["weights"]["card.identities.weight"].any()
    assert after["weights"]["card.identities.weight"].any()
    torch.testing.assert_close(before["weights"]["card.projection.weight"], after["weights"]["card.projection.weight"])
    args.out, args.checkpoint = tmp_path / "resumed.json", tmp_path / "resumed.pt"
    pending = tmp_path / "resumed-pending.pt"
    real_pick_rows = train.transfer_pick_rows
    real_report = train.transfer_report
    calls = 0

    def interrupt_source(*params):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("source interrupted")
        return real_pick_rows(*params)

    with monkeypatch.context() as scoped:
        scoped.setattr(train, "transfer_pick_rows", interrupt_source)
        with pytest.raises(RuntimeError, match="source interrupted"):
            train.transfer_experiment(args)
    state = torch.load(pending, weights_only=True)
    assert [row["picks"] for row in state["cursor"]["counts"]] == [18, 21]

    args.resume_transfer = True
    args.seed += 1
    with pytest.raises(ValueError, match="does not match"):
        train.transfer_experiment(args)
    args.seed -= 1
    calls = 0

    def interrupt_adaptation(*params):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("adaptation interrupted")
        return real_report(*params)

    with monkeypatch.context() as scoped:
        scoped.setattr(train, "transfer_report", interrupt_adaptation)
        with pytest.raises(RuntimeError, match="adaptation interrupted"):
            train.transfer_experiment(args)
    assert json.loads(args.out.read_text())["status"] == "zero_shot_complete"
    state = torch.load(pending, weights_only=True)
    assert [row["drafts"] for row in state["cursor"]["curve"]] == [1]
    train.transfer_experiment(args)
    assert not pending.exists()
    resumed = json.loads(args.out.read_text())
    assert resumed["zero_shot"] == report["zero_shot"]
    for actual, ref in zip(resumed["adaptation"], report["adaptation"], strict=True):
        assert {k: v for k, v in actual.items() if k != "elapsed_seconds"} == {
            k: v for k, v in ref.items() if k != "elapsed_seconds"
        }
    resumed_weights = torch.load(tmp_path / "resumed-adapted.pt", weights_only=True)["weights"]
    torch.testing.assert_close(resumed_weights, after["weights"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="unfinished"):
        train.transfer_experiment(args)

    args.out, args.checkpoint = tmp_path / "expired.json", tmp_path / "expired.pt"
    args.resume_transfer = False
    args.budget_seconds = 1e-9
    train.transfer_experiment(args)
    expired = json.loads(args.out.read_text())
    assert expired["status"] == "incomplete_source_budget"
    assert "zero_shot" not in expired and "adaptation" not in expired
    assert not args.checkpoint.exists()
    args.budget_seconds = 30

    # Exclude target labels from a zero-shot run even if its training archive has become invalid.
    part = target.manifest["arrays"]["train"]["history"][0]["file"]
    (target.path / part).write_bytes(b"changed target labels")
    args.adapt_drafts = []
    args.resume_transfer = False
    args.out, args.checkpoint = tmp_path / "zero-shot.json", tmp_path / "repeat.pt"
    train.transfer_experiment(args)
    assert json.loads(args.out.read_text())["zero_shot"] == report["zero_shot"]
    with pytest.raises(ValueError, match="changed transfer history"):
        premier_data.read_transfer(outputs["EOE"])


def test_table_schedule_is_independent_of_batch_and_order():
    packs, field = ["draft-a", "draft-a", "draft-b", "draft-c"], {"game-a": (0,), "game-b": (1,)}
    a, b = schedule_tables(20, "val", ["a", "b"], packs, field, 4)
    assert [b, a] == schedule_tables(20, "val", ["b", "a"], packs, field, 4)
    assert [a] == schedule_tables(20, "val", ["a"], packs, field, 4)
    assert len(a["packs"]) == 3 and all(len(r) == 8 for r in a["packs"])


def test_confirmation_never_opens_before_a_seal_and_refuses_reassigned_holdout(tmp_path):
    from bolt.premier_data import FrozenPremier, file_digest

    release = tmp_path / "frozen"
    release.mkdir()
    archive = release / "test.npz"
    # 24 unique openings per table; duplicate opponents must not create a new group.
    sources = [f"draft-{i:02d}" for i in range(48)]
    np.savez_compressed(
        archive,
        opening=np.ones((len(sources), 15), dtype=np.int16),
        opening_ids=sources, field_ids=["rival1", "rival2", "duplicate"],
        offsets=[0, 2, 4, 6], decks=[0, 1, 1, 1, 1, 0],
    )  # fmt: skip
    manifest = {"arrays": {"test": {"file": archive.name, "sha256": file_digest(archive)}}}
    frozen = FrozenPremier(release, manifest)
    with pytest.raises(ValueError, match="require a sealed"):
        frozen.field("test")
    out = tmp_path / "report"
    tables = frozen.confirmation_panel("fixed-protocol", 2, 1, 42, output=out)
    assert len(tables) == 2
    assert all(len(row) == 8 for t in tables for row in t["packs"])
    assert not set(tables[0]["sources"]) & set(tables[1]["sources"])
    assert len({r for t in tables for pack in t["packs"] for r in pack}) == 48
    assert tables == FrozenPremier(release, manifest).confirmation_panel("fixed-protocol", 2, 1, 42, output=out)
    with pytest.raises(ValueError, match="already spent"):
        FrozenPremier(release, manifest).confirmation_panel("better-seed", 2, 1, 7, output=out)
    with pytest.raises(ValueError, match="already spent"):
        FrozenPremier(release, manifest).confirmation_panel("fixed-protocol", 2, 1, 42, output=out / "other")
    with pytest.raises(ValueError, match="already spent"):
        frozen.confirmation_panel("fixed-protocol", 3, 1, 42, output=out)
    copy_path = tmp_path / "insufficient"
    copy_path.mkdir()
    (copy_path / archive.name).write_bytes(archive.read_bytes())
    with pytest.raises(ValueError, match="too few disjoint"):
        FrozenPremier(copy_path, manifest).confirmation_panel("large-protocol", 3, 1, 42, output=out)


def test_confirmation_rebuilds_and_checks_saved_decks_without_drafting_again(tmp_path):
    from eval_premier import confirmation_decks

    # isort: split
    from bolt.sim import FOUNDATIONS, pools_to_counts

    class Frozen:
        layout = FOUNDATIONS

        def packs(self, split):
            assert split == "test"
            return np.array([[1] * 13 + [2, 0]], dtype=np.int16)

    model = DraftTransformer(2, d=8, layers=1, heads=2).eval()
    cards = SimpleNamespace(n=2, names=["Spell", "Basic"], basic=np.array([False, True]))
    catalog = SimpleNamespace(supported=set(cards.names))
    calls = []

    def build(pools, tables):
        calls.append(tuple(t["id"] for t in tables))
        spell = pools_to_counts(pools[:, 0], 2)[:, 0].astype(int).clip(max=23)
        return np.stack((spell, 40 - spell), axis=1)

    table = {"id": "holdout", "seed": 12, "packs": [[0] * 8 for _ in range(3)]}
    decks = confirmation_decks(Frozen(), [table], {"candidate": model}, model,
                               {"candidate": build}, cards, catalog, tmp_path, 1)  # fmt: skip
    assert decks["candidate"] == [(0,) * 23 + (1,) * 17]
    assert calls == [("holdout",), ("holdout",)]
    assert json.loads((tmp_path / "candidate.json").read_text())[0]["deck"] == [23, 17]

    def illegal(pools, tables):
        return np.array([[40, 0]]) + np.array([[5, -5]])

    with pytest.raises(ValueError, match="illegal or unsupported"):
        confirmation_decks(Frozen(), [table], {"candidate": model}, model,
                           {"candidate": illegal}, cards, catalog, tmp_path, 1)  # fmt: skip


def confirmation_spec():
    from bolt.premier import RELEASED, SERVICE

    bundle = {"incumbent": "existing", "candidate": "selected"}
    manifest = {"id": "frozen", "arrays": {"test": {"sha256": "holdout"}},
                "exposure": {"excluded_test_ids": ["prior"], "confirmation_opened": False}}  # fmt: skip
    ranking = {name: [1, 3] for name in ("simulation", "practice", "redraft", "service")}
    metrics = {"median_pick_ms": 3, "p95_pick_ms": 4, "peak_rss_mib": 5}
    spec = {
        "endpoint": "stronger",
        "panel": {"groups": 100, "deals": 2, "seed": 8,
                  "exposure": {"test_array": "holdout", "fresh_holdout": True, "audit": "external audit",
                               "excluded_test_ids": ["prior"]}},
        "development": {"manifest": "frozen", "bundle": bundle, "pilot": "smart-1x2",
                        "selected_before_confirmation": True, "independent_groups": 32, "group_sd_upper": 0.03,
                        "gain_bounds": [0.01, 0.03], "bootstrap_95": [0.001, 0.07],
                        "time_to_target": {"target": 0.6, "target_set_from_control_before_screening": True,
                                           "matched_runs": [{"seed": i, "incumbent_seconds": 100 + i,
                                                             "candidate_seconds": 72 + i} for i in range(3)]}},
        "serving": {"bundle": bundle, "stateless_released_policy": RELEASED[SERVICE],
                    "history_replays": [{"legal": [1, 3], "pack_has_duplicates": True, "human_deviation": True,
                                         "rankings": copy.deepcopy(ranking)} for _ in range(2)],
                    "budgets": dict.fromkeys(metrics, 1.1),
                    "measurements": {"incumbent": metrics, "candidate": metrics.copy()}},
    }  # fmt: skip
    return spec, bundle, manifest


def test_confirmation_precommit_rejects_underpower_leakage_replay_and_speed_failures():
    from eval_premier import verify_readiness

    spec, bundle, manifest = confirmation_spec()
    assert verify_readiness(spec, bundle, manifest)["groups_required"] == 71
    spec["panel"]["groups"] = 70
    with pytest.raises(ValueError, match="at least 71"):
        verify_readiness(spec, bundle, manifest)
    spec["panel"]["groups"] = 100
    spec["panel"]["exposure"]["fresh_holdout"] = False
    with pytest.raises(ValueError, match="unused holdout"):
        verify_readiness(spec, bundle, manifest)
    spec["panel"]["exposure"]["fresh_holdout"] = True
    spec["serving"]["history_replays"][0]["rankings"]["service"].reverse()
    with pytest.raises(ValueError, match="rankings differ"):
        verify_readiness(spec, bundle, manifest)
    spec["serving"]["history_replays"][0]["rankings"]["service"].reverse()
    spec["serving"]["measurements"]["candidate"]["p95_pick_ms"] = 5
    with pytest.raises(ValueError, match="p95_pick_ms"):
        verify_readiness(spec, bundle, manifest)
    spec["serving"]["measurements"]["candidate"]["p95_pick_ms"] = 4
    spec["endpoint"] = "faster"
    assert len(verify_readiness(spec, bundle, manifest)["speed"]["time_ratio_by_seed"]) == 3
    spec["development"]["time_to_target"]["matched_runs"][0]["candidate_seconds"] = None
    with pytest.raises(ValueError, match="reach the preset target"):
        verify_readiness(spec, bundle, manifest)


def test_confirmation_retains_incumbent_on_unresolved_sensitivity_or_engine_errors():
    from bolt.premier import confirmation_endpoint

    good = {"independent_groups": 100, "bootstrap_95": [0.001, 0.06], "gain_bounds": [0.02, 0.05],
            "engine_errors": 0}  # fmt: skip
    scores = {key: good.copy() for key in ("primary", "smart", "contested", "worst_decile")}
    assert confirmation_endpoint(scores, "stronger", 100)["decision"] == "eligible"
    scores["smart"]["gain_bounds"] = [-0.4, 0.5]
    assert confirmation_endpoint(scores, "stronger", 100)["failures"] == ["smart could reverse the decision"]
    scores["smart"] = good.copy()
    scores["primary"]["bootstrap_95"] = [-0.007, 0.03]
    assert confirmation_endpoint(scores, "stronger", 100)["decision"] == "retain_incumbent"
    assert confirmation_endpoint(scores, "faster", 100)["decision"] == "eligible"
    scores["contested"]["engine_errors"] = 1
    assert confirmation_endpoint(scores, "faster", 100)["decision"] == "retain_incumbent"


def test_pairing_draw_retries_caps_and_cached_self_comparison(tmp_path):
    tables = [
        {"id": "a", "seed": 77, "sources": ["x"], "deals": ["deck"]},
        {"id": "b", "seed": 78, "sources": ["y"], "deals": ["deck"]},
    ]
    field = {"deck": (9,)}
    cand = [r for t in tables for r in paired_legs(t, (1,), field)]
    ctrl = [r for t in tables for r in paired_legs(t, (2,), field)]
    assert [leg["on_play"] for leg in cand[:2]] == [not cand[1]["on_play"], not cand[0]["on_play"]]
    for a, b in zip(cand, ctrl, strict=True):
        for x, y in zip(a["jobs"], b["jobs"], strict=True):
            assert x[1 - a["seat"]] == y[1 - a["seat"]]
            assert x[2:] == y[2:]
    draw, cap = cand[0]["jobs"][0], cand[1]["jobs"][0]
    winning = {job: f"p{leg['seat']}" for leg in cand for job in leg["jobs"]}
    losing = {job: f"p{1 - leg['seat']}" for leg in ctrl for job in leg["jobs"]}
    outcomes = winning | losing | {draw: "draw", cap: "move_cap"}
    seen = []

    def play(jobs):
        seen.extend(jobs)
        return [{"result": outcomes[job]} for job in jobs]

    with Cache(tmp_path / "cache.sqlite3") as cache:
        stats = {}
        rows = play_legs(cand + ctrl + cand, play, cache=cache, identity="pilot", stats=stats)
        assert stats == {
            "legs": 12,
            "played_attempts": 9,
            "cache_hits": 0,
            "duplicate_attempts": 5,
            "played_batches": 2,
        }
        assert [r["result"] for r in rows[0]["attempts"]] == ["draw", winning[cand[0]["jobs"][1]]]
        assert len(rows[1]["attempts"]) == 1
        assert play_legs(cand, play, cache=cache, identity="pilot", stats=stats) == rows[:4]
        assert stats["cache_hits"] == 5
        assert stats["played_attempts"] == 0
        assert len(seen) == 9
    result = score(rows[:4], rows[4:8], tables)
    assert result["gain_bounds"] == [0.75, 1.0]
    assert result["bootstrap_95"] == [0.5, 1.0]
    assert score(rows[:4], rows[8:], tables)["gain_bounds"] == [0.0, 0.0]
    linked = [tables[0], {**tables[1], "sources": ["x", "y"]}]
    assert score(rows[:4], rows[4:8], linked)["bootstrap_95"] is None
    with pytest.raises(ValueError, match="missing paired legs"):
        score(rows[:3], rows[4:7], tables)
    exhausted = play_legs(cand[:1], lambda jobs: [{"result": "draw"} for _ in jobs])
    assert len(exhausted[0]["attempts"]) == 4
    assert training_rewards(rows[:4], tables)[0] == [1]


def test_frozen_development_pair_has_no_release_selection_and_refuses_a_changed_resume(tmp_path, monkeypatch):
    import eval_premier as evaluation

    tables = [
        {"id": "t1", "seed": 11, "deals": ["field"], "sources": ["draft 1"]},
        {"id": "t2", "seed": 17, "deals": ["field"], "sources": ["draft 2"]},
    ]

    def panel(split):
        assert split == "val"
        return tables

    def field(split):
        assert split == "val"
        return {"field": (9,) * 40}

    frozen = SimpleNamespace(
        manifest={
            "id": "fixed",
            "scope": "fixture",
            "cards": CARDS,
            "registry": "fixed",
            "exposure": {},
            "arrays": {"val": {"sha256": "held-out"}},
        },
        panel=panel,
        field=field,
    )
    monkeypatch.setattr(evaluation, "read_frozen", lambda *args, **kwargs: frozen)
    monkeypatch.setattr(evaluation, "CardInfo", lambda: SimpleNamespace(names=CARDS, n=len(CARDS)))
    monkeypatch.setattr(evaluation.Catalog, "engine", lambda: Catalog(CARDS, frozenset(CARDS)))
    monkeypatch.setattr(evaluation, "draft_identity", lambda: {"split": "val"})
    monkeypatch.setattr(
        evaluation, "TreeMeter", lambda: SimpleNamespace(start=lambda: None, stop=lambda: 0, peak_mib=0)
    )

    def weights(path, n, *, expected=None, judge=False, names=None):
        return path.stem, {"sha256": expected or path.read_text()}

    def drafts(frozen, tables, policy, neighbors, *args, **kwargs):
        assert neighbors == "human"
        return {t["id"]: {"deck_counts": [40, 0] if policy == "control" else [0, 40]} for t in tables}

    played = 0

    def play(jobs):
        nonlocal played
        played += len(jobs)
        # Only the candidate's card beats the field; the outcome follows its physical seat.
        return [{"result": "p0" if (1 in a or (9 in a and 1 not in b)) else "p1", "turn": 5, "moves": 20}
                for a, b, *_ in jobs]  # fmt: skip

    monkeypatch.setattr(evaluation, "load_draft_weights", weights)
    monkeypatch.setattr(evaluation, "draft_arm", drafts)
    monkeypatch.setattr(evaluation, "pilot_runner", lambda *args, **kwargs: (play, {"pilot": "rules"}, {}))
    control, candidate = tmp_path / "control.pt", tmp_path / "candidate.pt"
    control.write_text("control weights")
    candidate.write_text("candidate weights")
    args = SimpleNamespace(
        development_pair=(control, candidate), contested_neighbors=None, human=tmp_path / "human.pt",
        judge=tmp_path / "judge.pt", fixture=True, low_cost=False, manifest=tmp_path / "manifest.json",
        out=tmp_path / "paired", cache=None, replay=True, max_moves=40, max_turns=10,
        pilot="rules", raw_pilot=None, threads=1, workers=0, draft_batch=1, game_batch=2,
    )  # fmt: skip
    report = evaluation.compare(args)
    assert report["status"] == "complete" and report["scope"] == "fixture-development-screen"
    assert report["scores"]["control"]["gain_bounds"] == [0.0, 0.0]
    assert report["scores"]["candidate"]["gain_bounds"] == [1.0, 1.0]
    assert "development_incumbent" not in report
    replay = json.loads((args.out / "replay.json").read_text())
    assert replay["matched"] and replay["roles"] == ["control", "candidate"]
    original_attempts = played
    assert evaluation.compare(args) == json.loads((args.out / "report.json").read_text())
    assert played == original_attempts
    candidate.write_text("changed checkpoint")
    with pytest.raises(ValueError, match="incompatible benchmark resume"):
        evaluation.compare(args)
    args.contested_neighbors = tmp_path / "alternate.pt"
    args.contested_neighbors.write_text(evaluation.RELEASED["human_model"])
    with pytest.raises(ValueError, match="alternate neighbors must differ"):
        evaluation.compare(args)
    args.contested_neighbors = None

    # The legacy mode retains an explicit released fallback even when a fixture arm wins.
    args.development_pair = None
    args.out = tmp_path / "released"
    originals = {"human_model": "human", "bot_ppo": "control", "bot_ppo_scratch": "scratch", "judge_b": "judge"}
    monkeypatch.setattr(
        evaluation, "load_released", lambda *args: {r: (model, {"sha256": r}) for r, model in originals.items()}
    )
    released = evaluation.compare(args)
    assert released["scope"] == "fixture" and released["development_incumbent"] == "bot_ppo"
    assert released["scores"]["bot_ppo_scratch"]["gain_bounds"] == [1.0, 1.0]


def test_premier_replays_paired_games_from_cache_across_chunk_sizes(tmp_path):
    be = pytest.importorskip("bolt_engine")
    plains, lions = map(be.index_of, ("Plains", "Savannah Lions"))
    island, think_twice = map(be.index_of, ("Island", "Think Twice"))
    table = {"id": "a", "seed": 7, "deals": ["field"]}
    legs = list(paired_legs(table, (plains,) * 17 + (lions,) * 23, {"field": (island,) * 17 + (think_twice,) * 23}))
    opts = {"max_moves": 18, "max_turns": 200, "trace": True}
    serial, identity, _ = pilot_runner("smart-1x2", None, workers=0, **opts)
    parallel, parallel_identity, _ = pilot_runner("smart-1x2", None, workers=2, chunk=1, **opts)
    expected = play_legs(legs, serial, identity=identity, fail_on_error=True)
    assert parallel_identity == identity
    assert all(row["attempts"][0]["result"] == "move_cap" for row in expected)
    assert all(len(row["attempts"][0]["actions"]) == 18 for row in expected)

    with Cache(tmp_path / "parallel.sqlite3") as cache:
        stats = {}
        actual = play_legs(legs, parallel, identity=identity, cache=cache, stats=stats, fail_on_error=True)
        assert actual == expected and stats["played_attempts"] == 2
        assert play_legs(legs, serial, identity=identity, cache=cache, stats=stats, fail_on_error=True) == expected
        assert stats["played_attempts"] == 0 and stats["cache_hits"] == 2


def test_engine_error_stops_later_batches_and_draw_retries(tmp_path):
    table = {"id": "a", "seed": 21, "deals": ["field", "field"]}
    legs = list(paired_legs(table, (1,), {"field": (2,)}))
    seen = []

    def fail(jobs):
        seen.extend(jobs)
        return [{"result": "draw"}, {"result": "error", "error": "game panicked"}]

    with Cache(tmp_path / "games.sqlite3") as cache:
        with pytest.raises(EngineGameError, match="game panicked") as exc:
            play_legs(legs, fail, batch=2, cache=cache, fail_on_error=True)
        assert seen == [legs[0]["jobs"][0], legs[1]["jobs"][0]]
        assert exc.value.job == seen[1]

        def recover(jobs):
            return [{"result": "turn_cap", "turn": 200, "moves": 1276} for _ in jobs]

        stats = {}
        recovered = play_legs(legs, recover, cache=cache, stats=stats, fail_on_error=True)
        assert stats["played_attempts"] == 4
        assert all(len(row["attempts"]) == 1 for row in recovered)
        assert training_rewards(recovered, [table])[0] == []


def test_full_development_checks_only_replay_uncached_attempts(tmp_path, monkeypatch):
    field = {"field": (4,)}
    tables = [{"id": f"val-{i}", "seed": i, "deals": ["field"] * 4, "sources": ["x"]} for i in range(32)]
    frozen = SimpleNamespace(field=lambda _: field, panel=lambda _: tables)
    decks = {k: np.tile(row, (32, 1)) for k, row in enumerate(([40, 0, 0], [0, 40, 0], [0, 0, 40]))}
    played = []

    def play(jobs):
        played.extend(jobs)
        return [{"result": "p0", "moves": 200, "turn": 9} for _ in jobs]

    monkeypatch.setattr(trainer, "draft_pools", lambda _, split, tables, role, *a, **kw: (decks[role], None))
    monkeypatch.setattr(trainer, "build_pool_decks", lambda pools, *a: pools)
    with Cache(tmp_path / "dev.sqlite3") as cache:
        cold = trainer.evaluate_models(frozen, 1, 0, None, None, None, play, control=decks[0], cache=cache)
        assert cold["legs"] == 256 and cold["games"]["played_attempts"] == 512
        assert cold["games"]["cache_hits"] == 0
        warm = trainer.evaluate_models(frozen, 2, 0, None, None, None, play, control=decks[0], cache=cache)
        assert warm["games"]["played_attempts"] == 256 and warm["games"]["cache_hits"] == 256
        assert set(played[:512]).isdisjoint(played[512:])
        assert len(played) == 768


def test_elapsed_budget_reserves_final_check_and_skips_missed_deadlines():
    def decide(elapsed, slot, pending=True, can_update=True):
        return budget_action(elapsed, slot, 90, 3, 12, 8, pending=pending, can_update=can_update)

    assert decide(12, 0) == ("evaluate", 0)
    assert decide(33, 0) == ("update", 1)
    assert decide(76, 1) == ("evaluate", 2)
    assert decide(83, 2) == ("stop", 3)
    assert decide(76, 2, pending=False) == ("stop", 3)


def test_elapsed_resume_does_not_repeat_a_completed_check(tmp_path, monkeypatch, cards):
    clock = [0.0]
    checks = []
    completed = []

    def run_update(frozen, i, model, *args, **kwargs):
        with torch.no_grad():
            next(model.parameters()).fill_(i)
        clock[0] += 12
        return {"iter": i, "trained_tables": 2}

    def evaluate(frozen, model, *args, **kwargs):
        i = round(next(model.parameters())[0, 0].item())
        checks.append(i)
        if len(checks) == 2:
            raise KeyboardInterrupt  # interrupted after the update's last.pt, before evaluating
        completed.append(i)
        clock[0] += 6
        return {"win_bounds": [i / 5, i / 5]}

    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(
        json.dumps(
            {
                "status": "complete",
                "scope": "benchmark",
                "scores": {},
                "identity": {"manifest": "freeze", "game": {"name": "smart-1x2"}},
                "development_incumbent": "bot_ppo",
            }
        )
    )
    report = tmp_path / "report.json"
    checkpoints = tmp_path / "checkpoints"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_premier.py",
            "--manifest",
            "fixture",
            "--benchmark-report",
            str(benchmark),
            "--out",
            str(report),
            "--checkpoint-dir",
            str(checkpoints),
            "--tables",
            "2",
            "--iters",
            "4",
            "--budget-seconds",
            "90",
            "--update-reserve-seconds",
            "12",
            "--eval-reserve-seconds",
            "8",
            "--target",
            "0.5",
        ],
    )
    monkeypatch.setattr(trainer, "monotonic", lambda: clock[0])
    monkeypatch.setattr(trainer, "runtime", lambda *_: None)
    monkeypatch.setattr(trainer, "CardInfo", lambda: cards)
    monkeypatch.setattr(trainer.Catalog, "engine", lambda: None)
    monkeypatch.setattr(
        trainer,
        "read_frozen",
        lambda *a, **kw: SimpleNamespace(
            manifest={"id": "freeze", "cards": cards.names},
            panel=lambda _: [],
        ),
    )
    monkeypatch.setattr(trainer, "load_draft_weights", lambda *a, **kw: (torch.nn.Linear(1, 1), {}))
    monkeypatch.setattr(trainer, "pilot_runner", lambda *a, **kw: (None, {}, {}))
    monkeypatch.setattr(trainer, "draft_identity", dict)
    monkeypatch.setattr(trainer, "draft_pools", lambda *a, **kw: (None, None))
    monkeypatch.setattr(trainer, "build_pool_decks", lambda *a: None)
    monkeypatch.setattr(trainer, "collect_update", run_update)
    monkeypatch.setattr(trainer, "evaluate_models", evaluate)
    with pytest.raises(KeyboardInterrupt):
        trainer.main()
    state = torch.load(checkpoints / "last.pt", weights_only=True)
    assert state["next_eval_slot"] == 1 and state["history"][-1]["iter"] == 3
    trainer.main()
    saved = json.loads(report.read_text())
    assert checks == [1, 3, 3, 4]
    assert completed == [1, 3, 4]
    assert [row["evaluation_deadline_seconds"] for row in saved["train"] if row["development"]] == [30, 60, 90]
    assert saved["time_to_target"] == 48
    assert saved["best_dev_lower_bound"] == 0.8


def test_ppo_credits_the_better_drafts_picks_and_resumes(tmp_path):
    torch.manual_seed(13)
    ref = DraftTransformer(2, d=8, layers=1, heads=2).eval()
    net = DraftTransformer(2, d=8, layers=1, heads=2).eval()
    net.load_state_dict(ref.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    args = SimpleNamespace(epochs=2, minibatch=4, clip=0.2, kl=0.05)
    log = {
        "pool": torch.zeros((4, 1), dtype=torch.long),
        "pack": torch.tensor([[1, 2]] * 4),
        "pack_number": torch.zeros(4, dtype=torch.long),
        "pick_number": torch.zeros(4, dtype=torch.long),
        "action": torch.tensor([0, 0, 1, 1]),
    }
    inputs = [log[key] for key in ("pool", "pack", "pack_number", "pick_number")]
    before = net(*inputs).softmax(1)[0, 0].item()
    rewards = np.array([0.75, 0.25])
    rl.learn_draft(net, ref, opt, log, rewards, args, seed=7)
    assert net(*inputs).softmax(1)[0, 0].item() > before
    ckpt = tmp_path / "state.pt"
    save_checkpoint(ckpt, {"model": net.state_dict(), "optimizer": opt.state_dict()})
    rl.learn_draft(net, ref, opt, log, rewards, args, seed=8)
    uninterrupted = net(*inputs).detach()
    state = torch.load(ckpt, weights_only=True)
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    rl.learn_draft(net, ref, opt, log, rewards, args, seed=8)
    torch.testing.assert_close(net(*inputs), uninterrupted, rtol=0, atol=0)


def decision_log(n_cards, seed=0):
    """Every (round, pick) once: pool slots filled from the front, pack cards in scattered slots."""
    gen = torch.Generator().manual_seed(seed)
    rows = [(r, k) for r in range(3) for k in range(14)]
    pool = torch.zeros(42, 42, dtype=torch.int16)
    pack = torch.zeros(42, 15, dtype=torch.int16)

    def cards(n):
        return torch.randint(1, n_cards + 1, (n,), generator=gen).to(torch.int16)

    for i, (r, k) in enumerate(rows):
        pool[i, : 14 * r + k] = cards(14 * r + k)
        slots = torch.randperm(15, generator=gen)[: 14 - k]
        pack[i, slots] = cards(14 - k)
    return {
        "pool": pool,
        "pack": pack,
        "pack_number": torch.tensor([r for r, _ in rows]),
        "pick_number": torch.tensor([k for _, k in rows]),
        "action": pack[torch.arange(42), (pack > 0).float().argmax(1)] - 1,
    }


def padded(model, log, idx):
    return model(*(log[key][idx] for key in ("pool", "pack", "pack_number", "pick_number")))


@pytest.mark.parametrize("layout,skip", [("padded", False), ("packed", False), ("padded", True)])
def test_sampled_log_probabilities_and_cached_anchors_match_the_rescoring_ppo_update(layout, skip):
    from bolt.rl import ppo_loss

    torch.manual_seed(5)
    ref = DraftTransformer(6, d=8, layers=1, heads=2).eval()
    log = decision_log(6)
    actions = log["action"].long()
    reward = np.linspace(0.0, 1.0, 42) ** 2
    advantage = torch.from_numpy((reward - reward.mean()) / (reward.std() + 1e-6)).float()
    args = SimpleNamespace(epochs=3, minibatch=8, clip=0.2, kl=0.05, learner_layout=layout, skip_forced=skip)
    # The original learner: padded rows, log probabilities and anchors scored again in every minibatch.
    expected = copy.deepcopy(ref)
    opt = torch.optim.SGD(expected.parameters(), lr=0.1)
    with torch.no_grad():
        old = torch.cat(
            [
                padded(expected, log, idx).log_softmax(1).gather(1, actions[idx, None]).squeeze(1)
                for idx in torch.arange(42).split(8)
            ]
        )
    gen = torch.Generator().manual_seed(9)
    for _ in range(args.epochs):
        for idx in torch.randperm(42, generator=gen).split(8):
            with torch.no_grad():
                anchor = padded(ref, log, idx)
            loss, _ = ppo_loss(
                padded(expected, log, idx), anchor, actions[idx], old[idx], advantage[idx], args.clip, args.kl
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expected.parameters(), 1.0)
            opt.step()
    rows = torch.arange(42)
    # With the sampling scores recorded during collection, and without them.
    for sample in ({**log, "logits": padded(ref, log, rows).clone()}, log):
        actual = copy.deepcopy(ref)
        rl.learn_draft(actual, ref, torch.optim.SGD(actual.parameters(), lr=0.1), sample, reward, args, seed=9)
        torch.testing.assert_close(padded(actual, log, rows), padded(expected, log, rows), atol=1e-5, rtol=1e-4)


def test_all_forced_adam_update_keeps_momentum_and_resumes(tmp_path):
    torch.manual_seed(17)
    ref = DraftTransformer(6, d=8, layers=1, heads=2).eval()
    policy = copy.deepcopy(ref)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    log = decision_log(6)
    args = SimpleNamespace(epochs=1, minibatch=21, clip=0.2, kl=0.05, learner_layout="packed", skip_forced=False)
    reward = np.array([0.9, 0.2])
    rl.learn_draft(policy, ref, opt, log, reward, args, seed=15)  # establish nonzero moments
    ckpt = tmp_path / "momentum.pt"
    save_checkpoint(ckpt, {"model": policy.state_dict(), "optimizer": opt.state_dict()})
    pack = log["pack"]
    forced = {**log, "pack": (pack != 0).to(pack.dtype) * (log["action"][:, None] + 1)}
    rl.learn_draft(policy, ref, opt, forced, reward, args, seed=16)
    resumed = copy.deepcopy(ref)
    resumed_opt = torch.optim.Adam(resumed.parameters(), lr=1e-3)
    state = torch.load(ckpt, weights_only=True)
    resumed.load_state_dict(state["model"])
    resumed_opt.load_state_dict(state["optimizer"])
    args.skip_forced = True
    rl.learn_draft(resumed, ref, resumed_opt, forced, reward, args, seed=16)
    torch.testing.assert_close(resumed.state_dict(), policy.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed_opt.state_dict()["state"], opt.state_dict()["state"], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ("late", "table"))
def test_branch_batch_zero_difference_never_pays_for_identical_decks(cards, mode):
    from bolt import sim

    torch.manual_seed(7)
    model = DraftTransformer(cards.n, d=8, layers=1, heads=2).eval()
    model.configure_history("prefix", width=4)
    sources = np.tile(np.r_[np.arange(1, 15), 0], (24, 1))
    opener = np.arange(24).reshape(3, 8)
    pools, log = sim.run_tables(
        None, 1, model, model, "cpu", None, seat0_greedy=True, opening=sources[opener][None], table_seeds=[11]
    )
    offers = log["pack"].reshape(1, 42, -1).numpy()
    picks = (pools[:, 0] - 1).numpy()

    def histories(split, batch, *, rng, limit):
        assert split == "train"
        yield ["source"], offers, picks

    def training(seed, ids, deals):
        return [
            {"id": name, "seed": 11, "deals": ["test"], "sources": [name], "packs": opener.tolist()} for name in ids
        ]

    def identical_builds(picks, tables):
        return np.tile([40, *([0] * (cards.n - 1))], (len(tables), 1))

    def no_games(jobs):
        pytest.fail("identical branch decks must not play")

    frozen = SimpleNamespace(histories=histories, training_tables=training, packs=lambda split: sources)
    args = SimpleNamespace(
        seed=1, branch_mode=mode, branch_scan=2, train_games=1, branch_prefixes=2, branch_worlds=2, branch_weight=1
    )
    report = trainer.branch_update(
        frozen, 1, model, model, cards, None, identical_builds, no_games, {}, None, None, args
    )
    assert report["played_attempts"] == 0
    assert {r["kind"] for r in report["pairs"]} == {"close", "random"}
    assert all(row["gain_bounds"] == [0, 0] and row["identical_decks"] == 2 for row in report["pairs"])


@pytest.mark.parametrize("mode", ("audit", "train"))
def test_sampled_reward_keeps_ppo_audits_fully_played_and_refuses_caps(mode):
    from bolt import deck_strength

    torch.manual_seed(7)
    actor = DraftTransformer(2, d=8, layers=1, heads=2).eval()
    scorer = deck_strength.DeckStrength(2, ["fixture"]).eval()
    tables = [{"id": str(i), "seed": i, "sources": [str(i)], "deals": ["deck"]} for i in range(4)]
    field = {"deck": (0,) * 40}
    legs = [leg for t in tables for leg in paired_legs(t, (1,) * 40, field, both_starts=False)]
    log = {"pack": torch.tensor([[1, 2]] * 8), "action": torch.tensor([0, 1, 0, 0, 1, 1, 1, 0])}

    def decisive(jobs):
        return [{"result": f"p{first}"} for _, _, _, first, _ in jobs]

    settings = scorer, 0, mode
    stats = {}
    kept, rewards, _, report = trainer.sampled_training_returns(tables, legs, actor, log, decisive, settings, 0, stats)
    assert kept == [0, 1, 2, 3] and len(rewards) == 4 and report["probability"] == 0.5
    if mode == "audit":
        assert stats["played_attempts"] == 4
        assert report["played_mean"] == rewards.mean() and np.isfinite(report["gradient_squared_error"])
    else:
        assert stats["played_attempts"] == 2
        kept, _, _, report = trainer.sampled_training_returns(
            tables, legs, actor, log, lambda jobs: [{"result": "turn_cap"} for _ in jobs], settings, 0, {}
        )
        assert not kept and report["incomplete"]


def test_factorial_premier_distinguishes_pair_improvement_from_single_components():
    tables = [{"id": name, "seed": i, "sources": [name], "deals": ["deck"]} for i, name in enumerate("abcd")]
    field = {"deck": (0,) * 40}

    def play(jobs):
        return [
            {"result": f"p{first}" if max(a if first == 0 else b) > 0 else f"p{1 - first}"}
            for a, b, _, first, _ in jobs
        ]

    def arm(card):
        return [leg for table in tables for leg in paired_legs(table, (card,) * 40, field)]

    old, new = arm(0), arm(1)
    rows = play_legs(old + old + old + new, play, identity="fixture")
    n = len(old)
    effects = trainer.factorial_effects(
        {k: rows[i * n : (i + 1) * n] for i, k in enumerate(("old", "builder", "drafter", "both"))},
        tables,
    )
    assert effects["both"]["gain"] == 0.5 and effects["both"]["development_gain_supported"]
    assert effects["builder"]["gain"] == effects["drafter"]["gain"] == 0
    assert effects["interaction"]["gain_bounds"] == [0.5, 0.5]


@pytest.mark.parametrize("schedule", ("alternating", "joint"))
def test_pair_schedule_uses_appropriate_reward_builder_and_retains_rollback(tmp_path, monkeypatch, cards, schedule):
    from bolt import deck_builder

    catalog = Catalog(tuple(cards.names), frozenset(cards.names))
    actor = torch.nn.Linear(1, 1)
    builds = deck_builder.DeckBuilder(cards, d=8, layers=1, heads=2)
    original = builds.keep.weight.detach().clone()
    builder = trainer.PairBuilder(builds, cards, None, np.ones(cards.n, dtype=bool), None, 1, 0)
    calls = []

    def tables(seed, ids, deals):
        return [{"id": key} for key in ids]

    frozen = SimpleNamespace(
        manifest={"id": "fixture", "scope": "fixture"}, training_tables=tables, development_tables=tables
    )
    args = SimpleNamespace(
        out=tmp_path / "report.json",
        cache=tmp_path / "cache.sqlite",
        seed=13,
        budget_seconds=60,
        pair_schedule=schedule,
        iters=1,
        pair_dev_tables=2,
        pair_dev_deals=1,
        tables=2,
        train_games=2,
        builder_lr=0.01,
    )
    pool = torch.ones((2, 8, 42), dtype=torch.long)
    monkeypatch.setattr(trainer, "draft_pools", lambda *a, **k: (pool, None))

    def prefs(_, batch, *a):
        calls.append(batch[0]["id"])
        return {"n": len(batch)}

    def fit(build, _, data, __):
        with torch.no_grad():
            build.model.keep.weight.add_(1)
        return data

    def update(*a, builder, tables, after_collection, **k):
        calls.append(tables[0]["id"])
        if schedule == "joint":
            torch.testing.assert_close(builder.model.keep.weight, original)
            after_collection(pool, tables, builder(pool, tables), None)
            torch.testing.assert_close(builder.model.keep.weight, original)
        else:
            assert after_collection is None
            torch.testing.assert_close(builder.model.keep.weight, original + 1)
        return {"trained_tables": 2}

    def evaluate(_, batch, old, new, *a):
        calls.append(batch[0]["id"])
        return {key: {"development_gain_supported": old is new} for key in ("both", "builder", "drafter")}, {}

    monkeypatch.setattr(trainer, "builder_preferences", prefs)
    monkeypatch.setattr(trainer, "fit_builder_preferences", fit)
    monkeypatch.setattr(trainer, "collect_update", update)
    monkeypatch.setattr(trainer, "evaluate_pair", evaluate)
    checkpoint_dir = tmp_path / "weights"
    trainer.pair_experiment(
        args, trainer.monotonic(), SimpleNamespace(peak_mib=0), {}, checkpoint_dir, frozen, actor,
        None, None, None, cards, catalog, None, {}, builder, None, None,
    )  # fmt: skip
    report = json.loads(args.out.read_text())
    assert report["status"] == "development_gate" and not report["rounds"][0]["accepted"]
    assert Path(report["last_validated_pair"]["builder"]["file"]) == checkpoint_dir / "initial" / "builder.pt"
    if schedule == "joint":
        assert calls == ["pair-actor-1-0", "pair-actor-1-0", "pair-1-factorial-0"]
    else:
        assert calls == ["pair-builder-1-0", "pair-1-builder-0", "pair-actor-1-0", "pair-1-factorial-0"]


def test_clear_decline_uses_paired_conservative_bounds():
    groups = [["a"], ["b"]]
    best = {"a": (0.2, 0.2), "b": (0.4, 0.4)}
    assert clear_decline({"a": (0.1, 0.1), "b": (0.3, 0.3)}, best, groups)
    assert not clear_decline({"a": (0.1, 0.3), "b": (0.3, 0.3)}, best, groups)


def test_draft_gae_does_not_mix_interleaved_tables():
    table = torch.tensor([0, 1, 1, 0, 1, 0])
    step = torch.tensor([0, 0, 1, 1, 2, 2])
    value = torch.tensor([0.4, 0.3, 0.5, 0.6, 0.7, 0.8], requires_grad=True)
    returns = torch.tensor([1.0, 0.0])
    mc = rl.terminal_advantages(table, step, value, returns)
    torch.testing.assert_close(mc, returns[table] - value)
    assert not mc.requires_grad
    short = rl.terminal_advantages(table, step, value, returns, lam=0.5)
    torch.testing.assert_close(short, torch.tensor([0.35, 0.125, -0.15, 0.3, -0.7, 0.2]))
    with pytest.raises(ValueError, match="complete"):
        rl.terminal_advantages(table, step.roll(1), value, returns, lam=0.5)


@pytest.mark.parametrize("layout", ["padded", "packed"])
def test_residual_cache_matches_uncached_updates_without_changing_encoder(layout):
    torch.manual_seed(21)
    ref = DraftTransformer(6, d=8, heads=2, layers=1).eval()
    actor = copy.deepcopy(ref)
    actor.configure_updates("residual")
    log = decision_log(6)
    rows = torch.arange(len(log["action"]))
    with torch.no_grad():
        torch.testing.assert_close(padded(actor, log, rows), padded(ref, log, rows), rtol=0, atol=0)
    control = copy.deepcopy(actor)
    rewards = np.linspace(0.0, 1.0, len(rows))
    args = SimpleNamespace(epochs=2, minibatch=7, clip=0.2, kl=0.05, learner_layout=layout, capacity="full")
    rl.learn_draft(control, ref, torch.optim.SGD([control.residual.weight], lr=0.3), log, rewards, args, seed=4)
    args.capacity = "residual"
    rl.learn_draft(actor, ref, torch.optim.SGD([actor.residual.weight], lr=0.3), log, rewards, args, seed=4)
    torch.testing.assert_close(padded(actor, log, rows), padded(control, log, rows), rtol=1e-5, atol=1e-6)
    assert not torch.equal(actor.residual.weight, torch.zeros_like(actor.residual.weight))
    for name, weight in ref.state_dict().items():
        torch.testing.assert_close(actor.state_dict()[name], weight, rtol=0, atol=0)


def test_critic_learns_from_terminal_rewards_and_resumes(tmp_path):
    torch.manual_seed(7)
    actor = DraftTransformer(6, d=8, heads=2, layers=1).eval()
    ref, critic = copy.deepcopy(actor), rl.DraftCritic(6)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=0.01)
    log = decision_log(6)
    split = 21
    log["table"] = torch.arange(2).repeat_interleave(split)
    log["step"] = torch.arange(split).repeat(2)
    log["critic"] = rl.critic_inputs(critic, log, None, None, "train", None, 6)
    rewards = np.array([1.0, 0.0])
    args = SimpleNamespace(epochs=3, minibatch=7, clip=0.2, kl=0.05, gae_lambda=0.95)

    def update(seed):
        with torch.no_grad():
            log["value"] = critic(log["critic"])
        return rl.learn_draft(actor, ref, opt, log, rewards, args, seed, critic=critic)

    initial = update(0)
    path = tmp_path / "state.pt"
    save_checkpoint(path, {"model": actor.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict()})
    later = update(1)
    assert later["value_mse"] < initial["value_mse"]
    expected = critic(log["critic"]).detach()
    state = torch.load(path, weights_only=True)
    actor.load_state_dict(state["model"])
    critic.load_state_dict(state["critic"])
    opt.load_state_dict(state["opt"])
    assert update(1) == later
    torch.testing.assert_close(critic(log["critic"]), expected, atol=0, rtol=0)


def test_privileged_critic_changes_only_future_trajectory_features():
    torch.manual_seed(14)
    actor = DraftTransformer(6, d=8, heads=2, layers=1).eval()
    critic = rl.DraftCritic(6, privileged=True)
    log = decision_log(6)
    log["offers"] = torch.ones(1, 42, 8, 15, dtype=torch.int16)
    pools = torch.ones(1, 8, 42, dtype=torch.int16)
    tables = [{"packs": np.arange(24).reshape(3, 8), "deals": ["opp"]}]
    frozen = SimpleNamespace(
        packs=lambda split: np.ones((24, 15), dtype=np.int16),
        field=lambda split: {"opp": (0,) * 40},
    )
    initial = rl.critic_inputs(critic, log, pools, frozen, "train", tables, 6)
    pools[:, 1:, 10] = 2
    later = rl.critic_inputs(critic, log, pools, frozen, "train", tables, 6)
    torch.testing.assert_close(initial[:11], later[:11], rtol=0, atol=0)
    assert not torch.equal(initial[11:], later[11:])
    before = padded(actor, log, torch.arange(42))
    log["offers"][:, :, 1:, :] = 3
    changed = rl.critic_inputs(critic, log, pools, frozen, "train", tables, 6)
    assert not torch.equal(later[0], changed[0])
    torch.testing.assert_close(before, padded(actor, log, torch.arange(42)), rtol=0, atol=0)


def test_allocation_profiles_two_independent_blocks_without_imputing_caps(tmp_path):
    from profile_premier import allocation_sample

    tables = [{"id": key, "seed": seed, "deals": ["field"] * 32} for key, seed in zip("abc", (1, 2, 3), strict=True)]
    field = {"field": (7,) * 40}
    decks = np.eye(3, dtype=int) * 40
    by_job = {
        leg["jobs"][0]: "move_cap" if table["id"] == "c" and leg["deal"] == 18 else f"p{leg['seat']}"
        for table, deck_id in zip(tables, range(3), strict=True)
        for leg in paired_legs(table, (deck_id,) * 40, field, both_starts=False)
    }
    calls = []

    def play(jobs):
        calls.extend(jobs)
        return [{"result": by_job[job]} for job in jobs]

    with Cache(tmp_path / "allocation.sqlite3") as cache:
        wins, excluded, rows = allocation_sample(tables, field, decks, play, "smart", cache, on_batch=None)
        assert len(calls) == len(rows) == 96
        for start in range(0, 96, 32):
            block = calls[start : start + 32]
            assert len({job[2] for job in block}) == 32
            assert len({job[-1] for job in block}) == 32
        assert excluded == ["c"]
        assert wins.tolist() == [[True] * 32, [True] * 32]
        replay, rejected, _ = allocation_sample(tables, field, decks, play, "smart", cache, on_batch=None)
        np.testing.assert_array_equal(replay, wins)
        assert rejected == excluded and len(calls) == 96


def test_game_allocation_separates_deck_quality_from_game_noise():
    from bolt.premier import variance_components

    rng = np.random.default_rng(0)
    quality = rng.beta(4, 4, size=600)
    wins = rng.random((600, 32)) < quality[:, None]
    out = variance_components(wins, draft_seconds=3.0, game_seconds=1.0, draws=300)
    between, within = quality.var(ddof=1), (quality * (1 - quality)).mean()
    assert abs(out["between_deck_variance"] - between) < 0.3 * between
    assert abs(out["within_deck_variance"] - within) < 0.15 * within
    assert not out["between_indistinguishable_from_zero"]
    for games, split in out["split_half"].items():
        assert split["games_per_half"] == int(games)
        assert abs(split["observed"] - split["predicted"]) < 0.12
    assert out["games_per_draft"] == pytest.approx((3.0 * within / between) ** 0.5, rel=0.45)
    lo, hi = out["games_per_draft_interval_95"]
    assert lo < out["games_per_draft"] < hi
    # An hour buys the most precise mean near that allocation, and the curve is flat around it.
    sd = {int(g): s for g, s in out["hour_sd_by_games_per_draft"].items()}
    assert min(sd, key=sd.get) in (4, 8)
    assert sd[16] > sd[8] and sd[2] > sd[8]
    # Without deck-to-deck differences there is nothing to divide by: report that instead.
    flat = variance_components(rng.random((300, 32)) < 0.5, draft_seconds=3.0, game_seconds=1.0, draws=300)
    assert flat["between_indistinguishable_from_zero"] and flat["games_per_draft"] is None
    assert flat["between_interval_95"][0] <= 0 <= flat["between_interval_95"][1]
    with pytest.raises(ValueError):
        variance_components(wins[:, :31], draft_seconds=3.0, game_seconds=1.0)


def test_checkpoints_are_named_after_the_run():
    root = ROOT / "checkpoints/draft"
    assert checkpoint_dir_for(Path("runs/draft/screen-a.json")) == root / "screen-a"
    assert checkpoint_dir_for(Path("runs/draft/screen-b/report.json")) == root / "screen-b"


def test_resume_ignores_engine_source_provenance_only():
    stored = {
        "actor": "a",
        "execution": {"game_workers": 4, "engine_source_sha256": "old-source"},
        "pilot": {"max_moves": 20, "engine": {"binary_sha256": "b", "base_source_tree": "old-tree"}},
    }
    edited = {
        "actor": "a",
        "execution": {"game_workers": 4, "engine_source_sha256": "new-source"},
        "pilot": {"max_moves": 20, "engine": {"binary_sha256": "b", "base_source_tree": "new-tree"}},
    }
    blocking = [k for k in changed_keys(stored, edited) if k not in PROVENANCE]
    assert blocking == []
    rebuilt = {**edited, "pilot": {**edited["pilot"], "engine": {"binary_sha256": "c", "base_source_tree": "t"}}}
    assert [k for k in changed_keys(stored, rebuilt) if k not in PROVENANCE] == ["pilot/engine/binary_sha256"]
    assert changed_keys({"a": 1}, {"a": 1, "b": None}) == ["b"]


def test_engine_watch_stops_a_run_on_a_rebuilt_binary(tmp_path):
    import hashlib
    import os

    binary = tmp_path / "engine.so"

    def install(content, mtime):
        binary.write_bytes(content)
        os.utime(binary, ns=(mtime, mtime))

    install(b"one", 10**15)
    check = engine_watch(binary, hashlib.sha256(b"one").hexdigest())
    check()
    install(b"one", 2 * 10**15)  # rewritten with the same bytes: the digest is what matters
    check()
    install(b"two", 3 * 10**15)
    with pytest.raises(RuntimeError, match="engine binary changed under the run"):
        check()
