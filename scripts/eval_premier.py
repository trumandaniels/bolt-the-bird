"""Benchmark released Premier drafters on the same frozen development tables."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import monotonic

from bolt.cards import CardInfo
from bolt.data import ROOT
from bolt.play_arena import Catalog, fingerprint
from bolt.play_runner import MAX_MOVES, MAX_TURNS, run_games, run_parallel
from bolt.premier import (
    PILOT_V3,
    RELEASED,
    SERVICE,
    Cache,
    TreeMeter,
    atomic_json,
    build_pool_decks,
    deck_ids,
    draft_pools,
    load_draft_weights,
    paired_legs,
    play_legs,
    score,
)
from bolt.premier_data import file_digest, read_frozen


def runtime(threads):
    import torch

    torch.set_num_threads(threads)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)


def engine_watch(binary, digest):
    """Return a check that fails once the installed engine differs from the digest a run started
    under. Spawned workers import the engine when they start, so a rebuild mid-run would mix two
    binaries under one recorded digest and one cache identity."""
    binary = Path(binary).resolve()
    stat = binary.stat()
    watched = (stat.st_mtime_ns, stat.st_size)

    def check():
        stat = binary.stat()
        if (stat.st_mtime_ns, stat.st_size) != watched and file_digest(binary) != digest:
            raise RuntimeError("engine binary changed under the run; restart under the rebuilt engine")

    return check


def pilot_runner(pilot, pilot_path, *, workers, max_moves, max_turns, trace=False, chunk=None, timings=None):
    import bolt_engine
    import torch

    from bolt.play_identity import engine_revision, load_checkpoint

    net = None
    checkpoint = None
    if pilot == "raw":
        if file_digest(pilot_path) != PILOT_V3:
            raise ValueError(f"raw play_v3.pt digest mismatch: {pilot_path}")
        net, checkpoint = load_checkpoint(pilot_path)
        checkpoint["config"] = net.config
    opts = dict(
        seats=(("net" if pilot == "raw" else pilot),) * 2,
        sample=False,
        record=(),
        trace=trace,
        distinct_caps=True,
        max_moves=max_moves,
        max_turns=max_turns,
    )
    # Chunking changes the sampled network's RNG streams; only opt in for the deterministic smart pilot.
    if chunk is not None and pilot != "smart-1x2":
        raise ValueError("explicit chunk sizes are only supported for the Premier smart pilot")
    run = (
        partial(run_parallel, net, workers=workers, chunk=chunk, timings=timings, isolate=True, **opts)
        if workers
        else partial(run_games, net, **opts)
    )
    engine = engine_revision()
    # A finished game depends on its inputs and the installed engine binary, never on which process
    # played it or on later edits to engine sources, so the cache identity carries the binary digest
    # only. The source digest and the thread layout are reported beside it as provenance and timing.
    identity = {
        "name": pilot,
        "open_decklist": pilot == "smart-1x2",
        "checkpoint": checkpoint,
        "engine": {key: value for key, value in engine.items() if key != "source_sha256"},
        "max_turns": max_turns,
        "max_moves": max_moves,
        "trace": trace,
        "runner": file_digest(ROOT / "src/bolt/play_runner.py"),
        "torch": str(torch.__version__),
        "model_sources": {name: file_digest(ROOT / "src/bolt" / name) for name in ("play_net.py", "play_encoding.py")}
        if net is not None
        else None,
    }
    execution = {
        "draft_torch_threads": torch.get_num_threads(),
        "game_workers": workers,
        "game_chunk": chunk,
        "game_torch_threads_per_process": 1 if workers else torch.get_num_threads(),
        "engine_source_sha256": engine.get("source_sha256"),
    }
    check = engine_watch(bolt_engine.__file__, engine["binary_sha256"])

    def played(jobs):
        results = run(jobs)["results"]
        check()  # before play_legs keeps the results in the evaluation cache
        return results

    return played, identity, execution


def released_paths(a):
    return {"human_model": a.human, "bot_ppo": a.service, "bot_ppo_scratch": a.scratch, "judge_b": a.judge}


def load_released(args, cards):
    paths = released_paths(args)
    # Validate every role before loading any model or creating a benchmark report.
    for role, path in paths.items():
        if file_digest(path) != RELEASED[role]:
            raise ValueError(f"released {role} digest mismatch: {path}")
    return {
        role: load_draft_weights(path, cards.n, expected=RELEASED[role], judge=role == "judge_b")
        for role, path in paths.items()
    }


def draft_identity():
    import torch

    return {
        name: file_digest(ROOT / rel)
        for name, rel in {
            "builder": "src/bolt/deckbuild.py",
            "judge": "src/bolt/judge.py",
            "cards": "assets/FDN_card_info.json",
            "card_code": "src/bolt/cards.py",
            "model": "src/bolt/models.py",
            "sim": "src/bolt/sim.py",
            "protocol": "src/bolt/premier.py",
        }.items()
    } | {"torch": str(torch.__version__), "threads": torch.get_num_threads()}


def draft_arm(frozen, tables, policy, neighbor, judge, cards, catalog, identity, cache, *, batch):
    records = {}
    missing = []
    for table in tables:
        key = fingerprint(["premier-draft-v1", identity, table])
        row = cache.get(key)
        if row is None:
            missing.append((table, key))
        else:
            records[table["id"]] = row
    for i in range(0, len(missing), batch):
        pending = missing[i : i + batch]
        pools, log = draft_pools(frozen, "val", [t for t, _ in pending], policy, neighbor, greedy=True, trace_all=True)
        decks = build_pool_decks(pools, judge, cards)
        rows = []
        for k, (table, key) in enumerate(pending):
            counts = decks[k]
            if any(cards.names[i] not in catalog.supported for i in counts.nonzero()[0]):
                raise ValueError(f"builder produced an unsupported {table['id']} card")
            row = {
                "table": table["id"],
                "pools": pools[k].tolist(),
                "offers": log["offers"][k].tolist(),
                "deck_counts": counts.tolist(),
                "lands": int(counts[cards.land].sum()),
            }
            rows.append((key, row))
            records[table["id"]] = row
        cache.put(rows)
    return records


def compare(a):
    started = monotonic()
    meter = TreeMeter()
    meter.start()
    runtime(a.threads)
    cards, cat = CardInfo(), Catalog.engine()
    frozen = read_frozen(a.manifest, cat, benchmark=not a.fixture)
    if frozen.manifest["cards"] != cards.names:
        raise ValueError("frozen card order differs from builder catalog")
    if a.fixture and frozen.manifest["scope"] != "fixture":
        raise ValueError("--fixture requires a fixture manifest")
    models = load_released(a, cards)
    field, tables = frozen.field("val"), frozen.panel("val")
    if a.fixture and len(tables) != 2:
        raise ValueError("fixture panel must have exactly two tables")
    play, game_protocol, execution = pilot_runner(
        a.pilot, a.raw_pilot, workers=a.workers, max_moves=a.max_moves, max_turns=a.max_turns
    )
    draft_protocol = draft_identity()
    identities = {role: identity for role, (_, identity) in models.items()}
    identity = {
        "manifest": frozen.manifest["id"],
        "roles": {
            "seat0": [k for k in models if k != "judge_b"],
            "neighbors": "human_model",
            "builder_judge": "judge_b",
            "evaluation_baseline": SERVICE,
            "kl_reference": None,
        },
        "weights": identities,
        "draft": draft_protocol,
        "game": game_protocol,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    report_path = a.out / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["identity"] != identity:
            raise ValueError("incompatible benchmark resume; use a different output folder")
        if report["status"] == "complete" and (not a.replay or "disagreement_replay_matched" in report):
            return report
    else:
        report = {
            "status": "running",
            "identity": identity,
            "scope": frozen.manifest["scope"],
            "low_cost_rules": a.pilot == "rules" and not a.fixture,
            "exposure": frozen.manifest["exposure"],
            "tables": len(tables),
            "arms": {},
            "preparation_seconds": monotonic() - started,
        }
    # Cost is measured per invocation, so a resume under another layout never mixes timings.
    report.update(execution=execution, played_attempts=0, game_seconds=0.0)
    atomic_json(report_path, report)
    # Separate cache identities deliberately allow changing only the pilot without redrafting.
    cache_path = a.cache or a.out.parent / "premier-cache.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows, decks = {}, {}
    with Cache(cache_path) as cache:
        for role in (SERVICE, "human_model", "bot_ppo_scratch"):
            arm_start = monotonic()
            records = draft_arm(
                frozen,
                tables,
                models[role][0],
                models["human_model"][0],
                models["judge_b"][0],
                cards,
                cat,
                [
                    frozen.manifest["arrays"]["val"]["sha256"],
                    frozen.manifest["registry"],
                    draft_protocol,
                    identities[role],
                    identities["human_model"],
                    identities["judge_b"],
                ],
                cache,
                batch=a.draft_batch,
            )
            decks[role] = records
            draft_seconds = monotonic() - arm_start
            leg_path = a.out / f"{role}.json"
            if role in report["arms"]:
                rows[role] = json.loads(leg_path.read_text())
                continue
            jobs = [
                r for table in tables for r in paired_legs(table, deck_ids(records[table["id"]]["deck_counts"]), field)
            ]
            game_start = monotonic()

            def collect_batch(inputs, results):
                nonlocal game_start
                now = monotonic()
                report["played_attempts"] += len(results)
                report["game_seconds"] += now - game_start
                report["peak_tree_rss_mib"] = meter.peak_mib
                atomic_json(report_path, report)
                game_start = now

            rows[role] = play_legs(
                jobs, play, identity=game_protocol, cache=cache, batch=a.game_batch, on_batch=collect_batch
            )
            atomic_json(leg_path, rows[role])
            report["arms"][role] = {"draft_seconds": draft_seconds, "legs": len(rows[role])}
            atomic_json(report_path, report)
        scoring = {role: score(legs, rows[SERVICE], tables) for role, legs in rows.items()}
        finalists = [role for role, result in scoring.items() if result["development_gain_supported"]]
        selected = SERVICE
        if (
            not a.fixture
            and not a.low_cost
            and a.pilot == "smart-1x2"
            and finalists
            and not any(s["engine_errors"] for s in scoring.values())
        ):
            selected = max(finalists, key=lambda k: scoring[k]["gain_bounds"][0])
        if report["played_attempts"]:
            cost = report["game_seconds"] / report["played_attempts"]
            report["seconds_per_uncached_attempt"] = cost
            legs_per_group = 2 * 2 * len(tables[0]["deals"])  # candidate and incumbent, both starts
            for result in scoring.values():
                result["projected_game_seconds_at_current_pilot"] = {
                    margin: None if n is None else n * legs_per_group * cost
                    for margin, n in result["independent_groups_for_80_percent_power"].items()
                }
        for role, records in decks.items():
            atomic_json(a.out / f"{role}-drafts.json", records)
        # Replay the first actual game disagreement using its recorded attempt's exact inputs.
        if a.replay:
            disagreement = next(
                (
                    (role, i)
                    for role, arm in rows.items()
                    if role != SERVICE
                    for i, row in enumerate(arm)
                    if row["attempts"][-1]["result"] != rows[SERVICE][i]["attempts"][-1]["result"]
                ),
                None,
            )
            if disagreement is not None:
                role, i = disagreement
                trace, _, _ = pilot_runner(
                    a.pilot, a.raw_pilot, workers=a.workers, max_moves=a.max_moves, max_turns=a.max_turns, trace=True
                )
                pair = [rows[name][i] for name in (SERVICE, role)]
                original = [row["attempts"][-1] for row in pair]
                traces = trace([row["jobs"][len(row["attempts"]) - 1] for row in pair])
                replayed = all(
                    all(x[k] == y[k] for k in ("result", "moves", "turn"))
                    for x, y in zip(original, traces, strict=True)
                )
                atomic_json(
                    a.out / "replay.json",
                    {"roles": [SERVICE, role], "matched": replayed, "legs": pair, "traces": traces},
                )
                report["disagreement_replay_matched"] = replayed
                if not replayed:
                    raise RuntimeError("Premier disagreement replay did not match the cached game")
    report["peak_tree_rss_mib"] = meter.stop()
    report.update(status="complete", scores=scoring, development_incumbent=selected)
    atomic_json(report_path, report)
    return report


def add_weights(ap):
    ap.add_argument("--human", type=Path, default=ROOT / "checkpoints/human_model.pt")
    ap.add_argument("--service", type=Path, default=ROOT / "checkpoints/draft/bot_ppo.pt")
    ap.add_argument("--scratch", type=Path, default=ROOT / "checkpoints/draft/bot_ppo_scratch.pt")
    ap.add_argument("--judge", type=Path, default=ROOT / "checkpoints/judge_b.pt")


def add_pilot(ap):
    ap.add_argument("--pilot", choices=("rules", "smart-1x2", "raw"), default="smart-1x2")
    ap.add_argument("--raw-pilot", type=Path, default=ROOT / "checkpoints/play/play_v3.pt")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument(
        "--workers", type=int, help="isolated single-threaded game workers; default one per thread, 0 in-process"
    )
    ap.add_argument("--max-moves", type=int, default=MAX_MOVES)
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)


def game_workers(ap, a):
    """Total compute stays at --threads: drafting uses that many torch threads, games that many workers."""
    workers = a.threads if a.workers is None else a.workers
    if workers < 0 or workers > a.threads:
        ap.error("use no more game workers than total threads")
    return workers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="shared draft/game cache; defaults to a sibling of the output folder")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--low-cost", action="store_true", help="label a rules-pilot comparison on real data")
    ap.add_argument("--draft-batch", type=int, default=4)
    ap.add_argument("--game-batch", type=int, default=32)
    ap.add_argument("--replay", action="store_true", help="replay and record the first played disagreement")
    add_weights(ap)
    add_pilot(ap)
    a = ap.parse_args()
    if a.pilot == "rules" and not (a.fixture or a.low_cost):
        ap.error("rules pilot requires --fixture or --low-cost")
    if min(a.threads, a.max_moves, a.max_turns, a.draft_batch, a.game_batch) < 1:
        ap.error("use positive limits and batch sizes")
    a.workers = game_workers(ap, a)
    report = compare(a)
    print(
        json.dumps(
            {
                role: {key: row[key] for key in ("win_bounds", "gain_bounds", "bootstrap_95", "engine_errors")}
                for role, row in report["scores"].items()
            },
            indent=2,
        )
    )
    print(f"Development incumbent: {report['development_incumbent']}")


if __name__ == "__main__":
    main()
