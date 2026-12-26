"""Evaluate Stage 4 builders offline or on paired Premier games; keep the historical judge report."""

import argparse
import json
from pathlib import Path

import numpy as np
from eval_premier import add_pilot, game_workers, pilot_runner, runtime

from bolt.builder_data import read_builder
from bolt.cards import CardInfo
from bolt.data import DATA, ROOT, split_of
from bolt.play_arena import Catalog, fingerprint
from bolt.premier import RELEASED, Cache, atomic_json
from bolt.premier_data import file_digest, read_frozen


def final_pools(n_cards):
    z = np.load(DATA / "FDN_picks.npz")
    draft, pool, pick, pk, pn = z["draft"], z["pool"], z["pick"], z["pick_number"], z["pack_number"]
    keys = z["draft_keys"]
    order = np.lexsort((pk, pn, draft))
    last = order[np.r_[np.flatnonzero(np.diff(draft[order])), len(order) - 1]]
    complete = (pn[last] == 2) & (pk[last] >= 12)
    last = last[complete]
    pools = np.zeros((len(last), n_cards), np.float32)
    for j, i in enumerate(last):
        ids = pool[i][pool[i] > 0] - 1
        np.add.at(pools[j], ids, 1)
        pools[j, pick[i]] += 1
    return {keys[draft[i]]: pools[j] for j, i in enumerate(last)}


def legacy(n):
    import torch

    from bolt.deckbuild import build_decks
    from bolt.judge import DeckJudge

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cards = CardInfo()
    judge = DeckJudge(cards.n).to(device)
    judge.load_state_dict(torch.load(DATA.parent / "checkpoints" / "judge.pt", map_location=device))
    judge.eval()

    pools = final_pools(cards.n)
    g = np.load(DATA / "FDN_games.npz")
    keys, decks = g["draft_key"], g["deck"]
    first = {}
    for i, k in enumerate(keys):  # the deck from each draft's first recorded game
        if k not in first and k in pools and split_of(k) == "test":
            first[k] = i
    chosen = list(first)[:n]
    human = decks[[first[k] for k in chosen]][:, : cards.n].astype(np.float32)
    pool = np.stack([pools[k] for k in chosen])
    ok = (human.sum(1) == 40) & (human <= pool + 20 * cards.basic).all(1)  # human deck came from this pool
    human, pool = human[ok], pool[ok]

    with torch.no_grad():
        human_wr = judge.win_rate(torch.as_tensor(human, device=device)).cpu().numpy()
    built, built_wr, pairs = build_decks(pool, judge, cards, device)
    nonbasic = ~cards.basic
    overlap = np.minimum(built, human)[:, nonbasic].sum(1) / np.maximum(human[:, nonbasic].sum(1), 1)

    r = {
        "pools": int(len(pool)),
        "human_judged_wr": float(human_wr.mean()),
        "builder_judged_wr": float(built_wr.mean()),
        "builder_better_share": float((built_wr > human_wr).mean()),
        "spell_overlap_with_human": float(overlap.mean()),
        "builder_rares_per_deck": float(built[:, cards.rare].sum(1).mean()),
        "human_rares_per_deck": float(human[:, cards.rare].sum(1).mean()),
    }
    for k, v in r.items():
        print(f"{k:<28} {v:.4f}" if isinstance(v, float) else f"{k:<28} {v}")
    res = DATA.parent / "results"
    (res / "builder_vs_human.json").write_text(json.dumps(r, indent=1))


def _builder(a, cards, catalog, provenance):
    from bolt.builder_checkpoint import load

    model, info = load(a.builder, "builder", cards, catalog)
    if info["provenance"]["premier"] != provenance["premier"] or info["provenance"]["scope"] != provenance["scope"]:
        raise ValueError("builder checkpoint and evaluation must share a Premier snapshot and scope")
    return model, info


def offline(a, cards, catalog):
    from bolt.builder_eval import offline_report, playable_mask

    data = read_builder(a.data, cards, catalog)
    model, info = _builder(a, cards, catalog, data.manifest)
    allowed = playable_mask(cards, catalog)
    report = offline_report(
        data.batches("val", a.batch, limit=a.limit), lambda p: model.build(p, allowed=allowed), cards, allowed=allowed
    )
    report.update(
        dataset=data.manifest["id"],
        scope=data.manifest["scope"],
        checkpoint=info,
        split="val",
        batch=a.batch,
        threads=a.threads,
    )
    atomic_json(a.out, report)
    return report


def _game_setup(a, cards, catalog):
    frozen = read_frozen(a.manifest, catalog, benchmark=not a.fixture)
    scope = "fixture" if a.fixture else "benchmark"
    if frozen.manifest["scope"] != scope or frozen.manifest["cards"] != cards.names:
        raise ValueError("Premier manifest scope or card catalog differs from the experiment")
    play, identity, execution = pilot_runner(
        a.pilot, a.raw_pilot, workers=a.workers, max_moves=a.max_moves, max_turns=a.max_turns
    )
    return frozen, play, identity, execution


def _ranker(a, cards, catalog, provenance, game):
    if a.strength is None:
        return None, None
    from bolt.builder_checkpoint import load

    model, info = load(a.strength, "strength", cards, catalog)
    if any(info["provenance"][key] != provenance[key] for key in ("premier", "scope")):
        raise ValueError("strength checkpoint and evaluation have different source snapshots or scopes")
    pilot = a.strength_pilot_id or fingerprint(game)
    return model.ranker(pilot), info | {"ranking_pilot": pilot}


def collect(a, cards, catalog):
    from bolt.builder_eval import outcome_batches, playable_mask
    from bolt.deck_strength import write_outcomes

    frozen, play, identity, _ = _game_setup(a, cards, catalog)
    data = read_builder(a.data, cards, catalog)
    source = {key: data.manifest[key] for key in ("premier", "scope")}
    if source["premier"] != frozen.manifest["id"]:
        raise ValueError("human builder data does not use this Premier manifest")
    model, builder = _builder(a, cards, catalog, source) if a.builder else (None, None)
    scorer, strength = _ranker(a, cards, catalog, source, identity)
    source.update(
        dataset=data.manifest["id"], builder=builder, strength=strength, seed=a.seed, deals=a.deals, pool_limit=a.limit
    )
    with Cache(a.cache) as cache:
        batches = outcome_batches(
            data,
            a.split,
            frozen.field(a.split),
            model,
            cards,
            allowed=playable_mask(cards, catalog),
            scorer=scorer,
            play=play,
            identity=identity,
            cache=cache,
            deals=a.deals,
            seed=a.seed,
            pool_batch=a.batch,
            game_batch=a.game_batch,
            limit=a.limit,
        )
        manifest = write_outcomes(a.out, cards, catalog, split=a.split, source=source, pilot=identity, batches=batches)
    return {key: manifest[key] for key in ("id", "split", "pilot_id", "outcomes")}


def paired(a, cards, catalog):
    import torch

    from bolt.builder_eval import paired_report, playable_mask

    frozen, play, identity, execution = _game_setup(a, cards, catalog)
    source = {"premier": frozen.manifest["id"], "scope": frozen.manifest["scope"]}
    model, builder = _builder(a, cards, catalog, source)
    ranker, strength = _ranker(a, cards, catalog, source, identity)
    baseline_path = a.baseline / "report.json"
    baseline = json.loads(baseline_path.read_text())
    roles = ("bot_ppo", "human_model", "bot_ppo_scratch")
    if (
        baseline["status"] != "complete"
        or baseline["identity"]["manifest"] != source["premier"]
        or not set(roles) <= baseline["arms"].keys()
        or any(baseline["identity"]["weights"][key]["sha256"] != RELEASED[key] for key in (*roles, "judge_b"))
    ):
        raise ValueError("expected a complete released-drafter baseline on this Premier panel")
    tables, field = frozen.panel("val"), frozen.field("val")
    provenance = source | {
        "split": "val",
        "baseline_sha256": file_digest(baseline_path),
        "builder": builder,
        "strength": strength,
        "game": identity,
        "execution": execution,
        "seed": a.seed,
        "refinement_steps": a.steps,
        "torch": str(torch.__version__),
        "code": {
            name: file_digest(ROOT / "src/bolt" / name)
            for name in ("deck_builder.py", "builder_eval.py", "deck_strength.py")
        },
    }
    report_path = a.out / "report.json"
    if report_path.exists() and json.loads(report_path.read_text())["identity"] != provenance:
        raise ValueError("incompatible paired builder report; use a different output directory")
    results = {}
    with Cache(a.cache) as cache:
        for role in roles:
            path = a.baseline / f"{role}-drafts.json"
            records = json.loads(path.read_text())
            result, logs = paired_report(
                tables,
                field,
                records,
                model,
                cards,
                allowed=playable_mask(cards, catalog),
                scorer=ranker,
                seed=a.seed,
                steps=a.steps,
                play=play,
                identity=identity,
                cache=cache,
                batch=a.game_batch,
            )
            result["cached_pools_sha256"] = file_digest(path)
            results[role] = result
            atomic_json(a.out / f"{role}-legs.json", logs)
            atomic_json(report_path, {"identity": provenance, "status": "running", "drafters": results})
    atomic_json(report_path, {"identity": provenance, "status": "complete", "drafters": results})
    return {role: {arm: r["gain_bounds"] for arm, r in result["scores"].items()} for role, result in results.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000, help="pool limit for the historical judge report")
    commands = ap.add_subparsers(dest="mode")
    off = commands.add_parser("offline", help="human agreement, legality, and inference cost; no games")
    out = commands.add_parser("collect", help="generate same-split decisive scorer labels using the Premier runner")
    pair = commands.add_parser("paired", help="rebuild cached Premier pools and play paired development games")
    for p in (off, out, pair):
        p.add_argument("--builder", type=Path, required=p is not out)
        p.add_argument("--out", type=Path, required=True)
    for p in (off, out):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--limit", type=int, required=p is out)
    off.add_argument("--threads", type=int, default=2)
    out.add_argument("--split", choices=("train", "val"), required=True)
    out.add_argument("--deals", type=int, default=4)
    pair.add_argument("--baseline", type=Path, required=True, help="completed eval_premier.py output directory")
    pair.add_argument("--steps", type=int, default=1)
    for p in (out, pair):
        add_pilot(p)
        p.add_argument("--fixture", action="store_true")
        p.add_argument("--low-cost", action="store_true", help="allow the rules pilot on real data")
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--cache", type=Path)
        p.add_argument("--game-batch", type=int, default=32)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--strength", type=Path)
        p.add_argument("--strength-pilot-id", help="freeze the ranking pilot across game-pilot sensitivity runs")
    a = ap.parse_args()
    if a.mode is None:
        legacy(a.n)
        return
    if a.threads < 1 or getattr(a, "batch", 1) < 1 or (getattr(a, "limit", None) is not None and a.limit < 1):
        ap.error("threads, batch and row limits must be positive")
    runtime(a.threads)
    if a.mode != "offline":
        if (
            min(a.max_moves, a.max_turns, a.game_batch, getattr(a, "deals", 1)) < 1
            or a.seed < 0
            or getattr(a, "steps", 0) < 0
        ):
            ap.error("invalid game limits, seed or refinement steps")
        if a.pilot == "rules" and not (a.fixture or a.low_cost):
            ap.error("rules pilot requires --fixture or --low-cost")
        if (a.strength and not a.builder) or (a.strength_pilot_id and not a.strength):
            ap.error("strength ranking requires a builder checkpoint and a strength checkpoint")
        if a.mode == "collect" and a.out.exists():
            ap.error("use a new outcome output directory")
        a.workers = game_workers(ap, a)
        a.cache = a.cache or a.out.parent / "premier-cache.sqlite3"
        a.cache.parent.mkdir(parents=True, exist_ok=True)
    cards, catalog = CardInfo(), Catalog.engine()
    print(json.dumps({"offline": offline, "collect": collect, "paired": paired}[a.mode](a, cards, catalog), indent=2))


if __name__ == "__main__":
    main()
