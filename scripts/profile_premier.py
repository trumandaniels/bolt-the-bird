"""Profile complete FP32 Premier updates without saving or selecting trained weights."""

import argparse
import hashlib
import json
import os
import platform
import resource
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile
from time import monotonic

# Spawned game workers re-run this file's top level, so PyTorch loads inside the functions
# that use it. Engine-only workers then stay small enough that four fit the memory guard.
from eval_premier import add_pilot, add_weights, draft_identity, load_released, pilot_runner, runtime
from train_premier import add_update_args, collect_update, evaluate_models

# isort: split
from bolt.cards import CardInfo
from bolt.play_arena import Catalog, fingerprint

# isort: split
from bolt.premier import (
    SERVICE,
    Cache,
    EngineGameError,
    TreeMeter,
    atomic_json,
    build_pool_decks,
    deck_ids,
    draft_pools,
    load_draft_weights,
    paired_legs,
    play_legs,
    variance_components,
)

# isort: split
from bolt.premier_data import file_digest, read_frozen

# isort: split
from bolt.sim import DRAFT_INPUTS


def resources():
    mine = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return mine.ru_utime + mine.ru_stime + children.ru_utime + children.ru_stime, mine.ru_maxrss / 1024


def machine():
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "loadavg_start": os.getloadavg()}


def profile_development(a, out, frozen, weights, chosen, neighbors, judge, cards, tables):
    """Two distinct frozen candidates through the trainer's full development cache path."""
    (threads,) = a.thread_counts
    runtime(threads)
    meter = TreeMeter()
    meter.start()
    play, pilot, execution = pilot_runner(
        a.pilot, a.raw_pilot, workers=threads, max_moves=a.max_moves, max_turns=a.max_turns
    )
    baseline = weights[chosen][0]
    begin, cpu = monotonic(), resources()[0]
    pools, _ = draft_pools(frozen, "val", tables, baseline, neighbors, greedy=True, compact=True)
    control = build_pool_decks(pools, judge, cards)
    out["incumbent_preparation"] = {"wall_seconds": monotonic() - begin, "tree_cpu_seconds": resources()[0] - cpu}
    out.update(development=[], pilot=pilot, execution=execution)
    with Cache(a.out.with_suffix(".sqlite3")) as cache:
        for role in ("bot_ppo_scratch", "human_model", SERVICE):
            if role == chosen:
                continue
            begin, cpu = monotonic(), resources()[0]
            result = evaluate_models(
                frozen,
                weights[role][0],
                baseline,
                neighbors,
                judge,
                cards,
                play,
                control=control,
                tables=tables,
                cache=cache,
                identity=pilot,
            )
            row = {
                "candidate": role,
                "wall_seconds": monotonic() - begin,
                "tree_cpu_seconds": resources()[0] - cpu,
                "games": result["games"],
                "unresolved_candidate_legs": result["legs"] - sum(result["outcomes"].get(p, 0) for p in ("p0", "p1")),
            }
            out["development"].append(row)
            atomic_json(a.out, out)
            print(f"development {role}: {row['wall_seconds']:.2f}s; {row['games']}", flush=True)
    out["peak_tree_rss_mib"] = meter.stop()
    out["status"] = "complete"
    atomic_json(a.out, out)


def allocation_sample(tables, field, decks, play, pilot, cache, *, on_batch):
    """Play two 16-game blocks per training pool, with independent opponents, starts and shuffles."""
    import numpy as np

    legs = [
        leg
        for table, deck in zip(tables, decks, strict=True)
        for leg in paired_legs(table, deck_ids(deck), field, both_starts=False)
    ]
    rows = play_legs(legs, play, identity=pilot, cache=cache, fail_on_error=True, on_batch=on_batch)
    valid = {"p0", "p1"}
    wins, incomplete = [], []
    for i, table in enumerate(tables):
        games = rows[32 * i : 32 * (i + 1)]
        if len(games) != 32 or any(row["table"] != table["id"] for row in games):
            raise ValueError("allocation study needs 32 ordered independent games per pool")
        final = [row["attempts"][-1]["result"] for row in games]
        if not all(result in valid for result in final):
            incomplete.append(table["id"])
        else:
            wins.append([result == f"p{row['seat']}" for result, row in zip(final, games, strict=True)])
    return np.asarray(wins, dtype=bool).reshape(-1, 32), incomplete, rows


def profile_allocation(a, out, frozen, baseline, neighbors, judge, cards):
    """Measure the nested allocation curve without selecting or training any policy."""
    if out["status"] == "complete":
        return
    (threads,) = a.thread_counts
    runtime(threads)
    meter = TreeMeter()
    meter.start()
    play, pilot, execution = pilot_runner(
        a.pilot, a.raw_pilot, workers=threads, max_moves=a.max_moves, max_turns=a.max_turns
    )
    start = monotonic()
    tables = frozen.training_tables(a.seed, [f"allocation-{i:05d}" for i in range(a.tables)], 32)
    field = frozen.field("train")
    pools = draft_pools(frozen, "train", tables, baseline, neighbors, greedy=True, compact=True)[0]
    decks = build_pool_decks(pools, judge, cards)
    trial = out.setdefault(
        "allocation",
        {
            "split": "train",
            "games_per_block": 16,
            "blocks": 2,
            "pools": len(tables),
            "draft_and_build_seconds": monotonic() - start,
            "played_attempts": 0,
            "game_seconds": 0.0,
        },
    )
    out.update(pilot=pilot, execution=execution)
    atomic_json(a.out, out)
    batch_start = monotonic()

    def record(_inputs, results):
        nonlocal batch_start
        trial["played_attempts"] += len(results)
        trial["game_seconds"] += monotonic() - batch_start
        out["peak_tree_rss_mib"] = meter.peak_mib
        atomic_json(a.out, out)
        batch_start = monotonic()

    try:
        with Cache(a.out.with_suffix(".sqlite3")) as cache:
            result, incomplete, rows = allocation_sample(tables, field, decks, play, pilot, cache, on_batch=record)
        atomic_json(a.out.with_suffix(".legs.json"), rows)
        trial["incomplete_pool_ids"] = incomplete
        trial["complete_pools"] = len(result)
        if incomplete:
            # Conditioning on decisive games may change the deck population or game-length distribution.
            trial["estimate"] = None
            trial["decision"] = "unresolved_games"
        elif not trial["played_attempts"] or not trial["game_seconds"]:
            raise ValueError("allocation profiling needs measured uncached game cost")
        else:
            trial["observed_win_by_prefix"] = {str(n): float(result[:, :n].mean()) for n in (2, 4, 8, 16, 32)}
            trial["estimate"] = variance_components(
                result,
                draft_seconds=trial["draft_and_build_seconds"] / len(tables),
                game_seconds=trial["game_seconds"] / trial["played_attempts"],
                seed=a.seed,
            )
            trial["decision"] = (
                "between_variance_unresolved" if trial["estimate"]["between_indistinguishable_from_zero"]
                else "estimated_not_validated_at_equal_time"
            )  # fmt: skip
        out["status"] = "complete"
    finally:
        out["peak_tree_rss_mib"] = meter.stop()
        atomic_json(a.out, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--benchmark-report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--thread-counts", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--repetitions", type=int, default=3)
    variants = ap.add_mutually_exclusive_group()
    variants.add_argument("--compare-compact", action="store_true", help="also time padded draft collection")
    variants.add_argument("--compare-game-chunks", action="store_true", help="compare two-game tasks to one per worker")
    variants.add_argument(
        "--compare-learner", choices=("packed", "skip-forced"), help="change only one learner setting"
    )
    variants.add_argument(
        "--development-cache", action="store_true", help="time two full checks without any PPO updates"
    )
    variants.add_argument(
        "--game-allocation", action="store_true", help="estimate game allocation using two 16-game training blocks"
    )
    ap.add_argument(
        "--eval-tables", type=int, default=1, help="development tables per update profile; 0 skips evaluation"
    )
    add_weights(ap)
    add_pilot(ap)
    add_update_args(ap)
    a = ap.parse_args()
    if (
        min(a.repetitions, a.train_games, a.epochs, a.minibatch, *a.thread_counts) < 1
        or a.eval_tables < 0
        or a.tables < 2
        or a.seed < 0
        or a.workers not in (None, 0)
    ):
        ap.error(
            "use positive profile counts, at least two tables, and omit --workers: one game worker runs per thread"
        )
    if len(set(a.thread_counts)) != len(a.thread_counts):
        ap.error("thread counts must be distinct")
    if (a.compare_learner or a.compare_compact or a.compare_game_chunks) and (
        a.learner_layout != "padded" or a.skip_forced
    ):
        ap.error("comparison modes require the unchanged learner control")
    if a.compare_game_chunks and a.pilot != "smart-1x2":
        ap.error("--compare-game-chunks requires the Premier smart pilot")
    if a.development_cache and (len(a.thread_counts) != 1 or a.out.exists() or a.out.with_suffix(".sqlite3").exists()):
        ap.error("--development-cache requires one thread count and a fresh output file")
    if a.game_allocation and (
        len(a.thread_counts) != 1 or a.tables < 3 or (a.out.with_suffix(".sqlite3").exists() and not a.out.exists())
    ):
        ap.error("--game-allocation needs at least three pools, one thread count and its own cache")
    if not a.fixture and a.pilot != "smart-1x2":
        ap.error("profile the primary smart-pilot workload on benchmark data")
    start = monotonic()
    from bolt.play_identity import engine_revision

    cold_cpu, _ = resources()
    runtime(a.thread_counts[0])
    cards = CardInfo()
    frozen = read_frozen(a.manifest, Catalog.engine(), benchmark=not a.fixture)
    report = json.loads(a.benchmark_report.read_text())
    if (
        report["status"] != "complete"
        or report["scope"] != ("fixture" if a.fixture else "benchmark")
        or report["identity"]["manifest"] != frozen.manifest["id"]
        or report["identity"]["game"]["name"] != a.pilot
    ):
        raise ValueError("profile requires a completed development comparison on the same panel and pilot")
    weights = load_released(a, cards)
    chosen = report["development_incumbent"]
    baseline, selected = weights[chosen]
    neighbors, _ = weights["human_model"]
    judge, _ = weights["judge_b"]
    panel = frozen.panel("val")
    tables = panel if a.development_cache else panel[: a.eval_tables]
    if frozen.manifest["cards"] != cards.names or (
        not (a.development_cache or a.game_allocation) and len(tables) != a.eval_tables
    ):
        raise ValueError("frozen catalog mismatch or insufficient development tables")
    identity = {
        "manifest": frozen.manifest["id"],
        "benchmark_report": file_digest(a.benchmark_report),
        "weights": {k: value for k, (_, value) in weights.items()},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "out"},
        "code": file_digest(__file__),
        "learner": file_digest(Path(__file__).with_name("train_premier.py")),
        "draft": draft_identity(),
        "game_runner": file_digest(Path(__file__).resolve().parents[1] / "src/bolt/play_runner.py"),
        "policy_loss": file_digest(Path(__file__).resolve().parents[1] / "src/bolt/rl.py"),
        "engine_binary_sha256": engine_revision()["binary_sha256"],
    }
    prep = {
        "wall_seconds": monotonic() - start,
        "tree_cpu_seconds": resources()[0] - cold_cpu,
        "peak_rss_mib": resources()[1],
    }
    if a.out.exists():
        out = json.loads(a.out.read_text())
        if out["identity"] != identity:
            raise ValueError("incompatible profile resume")
        prep = out["cold_preparation"]
    else:
        out = {
            "status": "running",
            "scope": report["scope"],
            "identity": identity,
            "machine": machine(),
            "cold_preparation": prep,
            "repetitions": [],
        }
        atomic_json(a.out, out)

    def failed(exc):
        out.update(status="engine_error", engine_failure={"job": exc.job, "outcome": exc.row})
        atomic_json(a.out, out)

    if a.development_cache or a.game_allocation:
        try:
            if a.game_allocation:
                profile_allocation(a, out, frozen, baseline, neighbors, judge, cards)
            else:
                profile_development(a, out, frozen, weights, chosen, neighbors, judge, cards, tables)
        except EngineGameError as exc:
            failed(exc)
            raise
        return
    done = {(row["rep"], row["threads"], row["variant"]): row for row in out["repetitions"]}
    model, _ = load_draft_weights(
        getattr(a, {SERVICE: "service", "human_model": "human", "bot_ppo_scratch": "scratch"}[chosen]),
        cards.n,
        expected=selected["sha256"],
    )
    initial = baseline.state_dict()

    def run(rep, threads, variant):
        import torch

        compact = variant != "padded-draft"
        settings = argparse.Namespace(
            **(
                vars(a)
                | {
                    "learner_layout": "packed" if variant == "packed" else a.learner_layout,
                    "skip_forced": a.skip_forced or variant == "skip-forced",
                }
            )
        )

        meter = TreeMeter()
        meter.start()
        runtime(threads)
        torch.manual_seed(a.seed)
        model.load_state_dict(initial)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        # Total compute equals the thread count under test: torch threads draft and learn,
        # the same number of single-threaded workers plays the games.
        timings = []
        play, pilot, execution = pilot_runner(
            a.pilot,
            a.raw_pilot,
            workers=threads,
            max_moves=a.max_moves,
            max_turns=a.max_turns,
            chunk=2 if variant == "chunks-of-2" else None,
            timings=timings,
        )
        phases = {}
        replay = {}
        state = {}

        def phase(name, f, *args, **kw):
            start_pool = len(timings)
            begin, cpu0 = monotonic(), resources()[0]
            value = f(*args, **kw)
            phases[name] = {
                "wall_seconds": monotonic() - begin,
                "tree_cpu_seconds": resources()[0] - cpu0,
                "peak_rss_mib": resources()[1],
            }
            if len(timings) > start_pool:
                phases[name]["worker_pools"] = timings[start_pool:]
            if name == "draft":
                pools, log = value
                replay["pools"] = hashlib.sha256(pools.numpy()).hexdigest()
                replay["offers"] = hashlib.sha256(log["pack"].numpy()).hexdigest()
                replay["actions"] = hashlib.sha256(log["action"].numpy()).hexdigest()
                state["log"] = log
            elif name == "games":
                replay["games"] = fingerprint(value)
            return value

        begin, cpu = monotonic(), resources()[0]
        played = collect_update(
            frozen, 1, model, neighbors, baseline, judge, cards, opt, play, settings, phase, compact=compact
        )
        if played["trained_tables"] < 2 or played["outcomes"].get("error"):
            raise RuntimeError(f"profile did not complete a valid update: {played}")
        update_seconds = monotonic() - begin
        with TemporaryFile(dir=a.out.parent) as checkpoint:
            phase("checkpoint", torch.save, {"model": model.state_dict(), "optimizer": opt.state_dict()}, checkpoint)
        dev = None
        if tables:
            dev = phase(
                "evaluation", evaluate_models, frozen, model, baseline, neighbors, judge, cards, play, tables=tables
            )
        wall = {name: value["wall_seconds"] for name, value in phases.items()}
        # The updated policy on the rows it was trained on: comparable within FP32 tolerance
        # even where a first Adam step amplifies a sign change in a near-zero gradient.
        log = state["log"]
        actions = log["action"].long()
        n = len(actions)
        with torch.no_grad():
            logp = torch.cat(
                [
                    model(*(log[key][idx] for key in DRAFT_INPUTS))
                    .log_softmax(1)
                    .gather(1, actions[idx, None])
                    .squeeze(1)
                    for idx in torch.arange(n).split(256)
                ]
            ).tolist()
        return {
            "rep": rep,
            "peak_tree_rss_mib": meter.stop(),
            "threads": threads,
            "compact": compact,
            "variant": variant,
            "replay": replay,
            "updated_logp": logp,
            "pilot": pilot,
            "execution": execution,
            "identities": draft_identity(),
            "wall_seconds": monotonic() - begin,
            "tree_cpu_seconds": resources()[0] - cpu,
            "peak_rss_mib": resources()[1],
            "update_seconds": update_seconds,
            "phase": phases,
            "played": played,
            "drafts_per_second": a.tables / wall["draft"],
            "attempts_per_second": played["attempts"] / wall["games"],
            "policy_rows_per_second": played["trained_tables"] * 42 * a.epochs / wall["learner"],
            "development_win_bounds": dev["win_bounds"] if dev else None,
            "development_games": dev["games"] if dev else None,
        }

    challenger = "padded-draft" if a.compare_compact else "chunks-of-2" if a.compare_game_chunks else a.compare_learner
    variants = ("control", challenger) if challenger else ("control",)
    # One warm-up per configuration. Change order without changing any scheduled game or PPO minibatch.
    for rep in range(a.repetitions + 1):
        order = a.thread_counts if rep % 2 else a.thread_counts[::-1]
        for threads in order:
            for variant in variants if rep % 2 else reversed(variants):
                if (rep, threads, variant) not in done:
                    try:
                        entry = run(rep, threads, variant)
                    except EngineGameError as exc:
                        failed(exc)
                        raise
                    done[rep, threads, variant] = entry
                    out["repetitions"].append(entry)
                    atomic_json(a.out, out)
                    print(
                        f"{'warm-up' if rep == 0 else f'rep {rep}'}; {threads} threads; "
                        f"{variant}: {entry['update_seconds']:.2f}s update",
                        flush=True,
                    )
            if challenger:
                control, candidate = done[rep, threads, "control"], done[rep, threads, challenger]
                if control["replay"] != candidate["replay"]:
                    raise RuntimeError(f"{challenger} replay diverged (rep {rep}, {threads} threads)")
                delta = max(abs(x - y) for x, y in zip(control["updated_logp"], candidate["updated_logp"], strict=True))
                out.setdefault("max_abs_updated_logp_delta", {})[f"rep {rep}, {threads} threads"] = delta
                if delta > (0 if a.compare_game_chunks else 1e-3):
                    raise RuntimeError(f"{challenger} updates disagree beyond FP32 tolerance: {delta}")
                atomic_json(a.out, out)
    # Identical decks must play identically however many threads or workers produced them.
    layouts = defaultdict(set)
    for row in out["repetitions"]:
        layouts[row["replay"]["pools"]].add(row["replay"]["games"])
    if any(len(games) != 1 for games in layouts.values()):
        raise RuntimeError("game results changed with the thread or worker layout")
    measured = [r for r in out["repetitions"] if r["rep"] and r["compact"]]
    out["dominant_update_stage"] = max(
        ("draft", "build", "games", "learner"),
        key=lambda stage: sum(r["phase"][stage]["wall_seconds"] for r in measured),
    )
    if challenger:
        out["matched_update_summary"] = {}
        for threads in a.thread_counts:
            by_variant = [
                [done[r, threads, v]["update_seconds"] for r in range(1, a.repetitions + 1)] for v in variants
            ]
            control, candidate = by_variant
            out["matched_update_summary"][str(threads)] = {
                v: {"median": median(times), "min": min(times), "max": max(times)}
                for v, times in zip(variants, by_variant, strict=True)
            } | {
                "control_over_challenger_ratio": median(control) / median(candidate),
                "challenger_faster_in_all_pairs": all(b < a for a, b in zip(control, candidate, strict=True)),
            }
    out["machine"]["loadavg_end"] = os.getloadavg()
    out["status"] = "complete"
    atomic_json(a.out, out)
    print(f"Dominant update stage: {out['dominant_update_stage']}")


if __name__ == "__main__":
    main()
