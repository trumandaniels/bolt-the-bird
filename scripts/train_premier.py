"""Train a drafter against a frozen independent Mythic field after development benchmarking."""

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np

# Spawned game workers re-run this file's top level, so PyTorch loads inside the functions
# that use it. Engine-only workers then stay small enough that four fit the memory guard.
from eval_premier import add_pilot, add_weights, draft_identity, game_workers, pilot_runner, released_paths, runtime

# isort: split
from bolt.cards import CardInfo
from bolt.data import ROOT
from bolt.play_arena import Catalog
from bolt.premier import (
    RELEASED,
    Cache,
    EngineGameError,
    TreeMeter,
    atomic_json,
    bounds,
    build_pool_decks,
    deck_ids,
    draft_pools,
    load_draft_weights,
    paired_legs,
    play_legs,
    score,
)
from bolt.premier_data import file_digest, read_frozen
from bolt.sim import PACK, ROUNDS, keyed_seed

POSITIONS = PACK * ROUNDS
INPUTS = ("pool", "pack", "pack_number", "pick_number")


def learn(model, ref, opt, log, reward, args, seed):
    """One clipped PPO update over the collected rows; returns the diagnostics averaged per step."""
    import torch

    # isort: split
    from bolt.rl import masked_kl, packed_draft_scorer, ppo_loss
    from bolt.sim import forced_picks

    def padded(model, idx):
        return model(*(log[key][idx] for key in INPUTS))

    scorer = packed_draft_scorer(log) if getattr(args, "learner_layout", "padded") == "packed" else padded
    forced = forced_picks(log["pack"])[0] if getattr(args, "skip_forced", False) else None

    def score_rows(policy, idx):
        if forced is None:
            return scorer(policy, idx)
        free = (~forced[idx]).nonzero(as_tuple=True)[0]
        if len(free) == len(idx):
            return scorer(policy, idx)
        # Singleton log probability, KL and entropy are exactly zero. Include these constant rows
        # in PPO's reduction so the loss denominator and optimizer step sequence stay unchanged.
        logits = torch.full((len(idx), policy.n_cards), -torch.inf)
        logits.scatter_(1, actions[idx, None], 0.0)
        return logits.index_copy(0, free, scorer(policy, idx[free])) if len(free) else logits

    n = len(log["action"])
    actions = log["action"].long()
    advantage = torch.from_numpy((reward - reward.mean()) / (reward.std() + 1e-6)).float()
    advantage = advantage.repeat_interleave(n // len(reward))
    batches = [idx for idx in torch.arange(n).split(args.minibatch)]
    with torch.no_grad():
        # The sampling policy and the frozen reference do not change within an update: score both once.
        sampled = log.get("logits")
        if sampled is None:  # not recorded while sampling: the unchanged actor is the sampling policy
            sampled = torch.cat([score_rows(model, idx) for idx in batches])
        anchor = torch.cat([score_rows(ref, idx) for idx in batches])
        old = sampled.log_softmax(1).gather(1, actions[:, None]).squeeze(1)
    gen = torch.Generator().manual_seed(seed)
    totals, steps = defaultdict(float), 0
    # Keep dropout off for both collection and PPO ratios.
    for _ in range(args.epochs):
        for idx in torch.randperm(n, generator=gen).split(args.minibatch):
            logits = score_rows(model, idx)
            loss, row = ppo_loss(logits, anchor[idx], actions[idx], old[idx], advantage[idx], args.clip, args.kl)
            opt.zero_grad(set_to_none=True)
            if loss.requires_grad:
                loss.backward()
            else:
                # Adam still updates its moments on an all-forced minibatch.
                for parameter in model.parameters():
                    if parameter.requires_grad:
                        parameter.grad = torch.zeros_like(parameter)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                lp = logits.log_softmax(1)
                legal = torch.isfinite(lp)
                lp = lp.masked_fill(~legal, 0.0)
                totals["reference_kl"] += row["kl"]
                totals["policy_kl"] += masked_kl(logits, sampled[idx]).mean().item()
                totals["entropy"] += -(lp.exp() * legal * lp).sum(1).mean().item()
                totals["clipped"] += row["clipped"]
                totals["grad_norm"] += norm.item()
            steps += 1
    return {key: value / steps for key, value in totals.items()}


def training_rewards(rows, tables):
    """Return complete-table indices and rewards; never use a partial/capped table."""
    wins = {table["id"]: [] for table in tables}
    excluded = set()
    outcomes = Counter()
    for row in rows:
        result = row["attempts"][-1]["result"]
        outcomes[result] += 1
        lo, hi = bounds(row)
        wins[row["table"]].append(lo)
        if lo != hi:
            excluded.add(row["table"])
    indices = [i for i, table in enumerate(tables) if wins[table["id"]] and table["id"] not in excluded]
    return indices, np.asarray([np.mean(wins[tables[i]["id"]]) for i in indices]), dict(outcomes)


def collect_update(
    frozen, iteration, model, neighbors, ref, judge, cards, opt, play, args, phase, *, compact=True, builder=None
):
    import torch

    tables = frozen.training_tables(
        args.seed, [f"update-{iteration}-{i}" for i in range(args.tables)], args.train_games
    )
    pools, log = phase(
        "draft",
        draft_pools,
        frozen,
        "train",
        tables,
        model,
        neighbors,
        greedy=False,
        compact=compact,
        skip_forced=getattr(args, "skip_forced", False),
    )
    counts = (
        phase("build", build_pool_decks, pools, judge, cards)
        if builder is None
        else phase("build", builder, pools, tables)
    )
    field = frozen.field("train")
    jobs = [
        leg
        for table, row in zip(tables, counts, strict=True)
        for leg in paired_legs(table, deck_ids(row), field, both_starts=False)
    ]
    game_stats = {}
    rows = phase("games", play_legs, jobs, play, stats=game_stats, fail_on_error=True)
    kept, rewards, outcomes = training_rewards(rows, tables)
    if len(kept) >= 2:
        if len(kept) != len(tables):
            index = (torch.as_tensor(kept)[:, None] * POSITIONS + torch.arange(POSITIONS)).flatten()
            log = {key: item[index] for key, item in log.items()}
        learner = phase(
            "learner", learn, model, ref, opt, log, rewards, args, keyed_seed(args.seed, "learner", iteration)
        )
    return {
        "iter": iteration,
        "learner": learner if len(kept) >= 2 else None,
        "outcomes": outcomes,
        "attempts": game_stats["played_attempts"],
        "trained_tables": len(kept) if len(kept) >= 2 else 0,
        "excluded_tables": len(tables) - len(kept),
        "game_stats": game_stats,
        "win_rate": float(rewards.mean()) if len(rewards) else None,
    }


def evaluate_models(
    frozen,
    model,
    baseline,
    neighbors,
    judge,
    cards,
    play,
    *,
    control=None,
    tables=None,
    cache=None,
    identity=None,
    builder=None,
):
    """Paired development score against the incumbent, whose decks are identical at every evaluation."""
    field = frozen.field("val")
    tables = frozen.panel("val") if tables is None else tables
    arms = []
    for policy, fixed in ((model, None), (baseline, control)):
        if fixed is None:
            pools, _ = draft_pools(frozen, "val", tables, policy, neighbors, greedy=True, compact=True)
            fixed = build_pool_decks(pools, judge, cards) if builder is None else builder(pools, tables)
        arms.append(
            [leg for table, row in zip(tables, fixed, strict=True) for leg in paired_legs(table, deck_ids(row), field)]
        )
    stats = {}
    rows = play_legs(arms[0] + arms[1], play, identity=identity, cache=cache, stats=stats, fail_on_error=True)
    return score(rows[: len(arms[0])], rows[len(arms[0]) :], tables) | {"games": stats}


def frozen_builder(args, cards, catalog, manifest, benchmark_path, chosen, judge, pilot):
    """Load only a fixed-pool winner evaluated against the same greedy control under both pilots."""
    from bolt import builder_checkpoint, builder_eval, sim

    primary_path, sensitivity_path = args.builder_reports
    primary, sensitivity = (json.loads(path.read_text()) for path in args.builder_reports)
    if any(report["status"] != "complete" for report in (primary, sensitivity)):
        raise ValueError("paired builder evaluations must both be complete")
    identity, second = (report["identity"] for report in (primary, sensitivity))
    first_role, second_role = (report["drafters"][chosen] for report in (primary, sensitivity))
    invariant = identity.keys() - {"game", "execution"}
    if (
        identity["premier"] != manifest
        or identity["scope"] != "benchmark"
        or identity["split"] != "val"
        or identity["baseline_sha256"] != file_digest(benchmark_path)
        or any(second.get(k) != identity[k] for k in invariant)
        or first_role["cached_pools_sha256"] != second_role["cached_pools_sha256"]
        or second["game"]["name"] != "raw"
        or identity["game"]["engine"]["binary_sha256"] != second["game"]["engine"]["binary_sha256"]
        or any(identity["game"][cap] != second["game"][cap] for cap in ("max_turns", "max_moves"))
        or identity["game"] != pilot
    ):
        raise ValueError("expected matching completed smart and raw paired builder evaluations")
    primary_score, secondary_score = (role["scores"]["challenger"] for role in (first_role, second_role))
    if (
        not primary_score["development_gain_supported"]
        or primary_score["engine_errors"]
        or secondary_score["engine_errors"]
        or secondary_score["gain_bounds"][0] <= 0
    ):
        raise ValueError("no supported builder gain for the incumbent under both pilots; retain the greedy builder")

    model, info = builder_checkpoint.load(args.builder, "builder", cards, catalog)
    if info != identity["builder"]:
        raise ValueError("builder checkpoint differs from the paired evaluations")
    ranker = None
    strength = identity["strength"]
    if args.builder_strength is not None:
        model_strength, info = builder_checkpoint.load(args.builder_strength, "strength", cards, catalog)
        if strength is None or any(info[key] != strength[key] for key in info):
            raise ValueError("strength checkpoint differs from the paired evaluations")
        ranker = model_strength.ranker(strength["ranking_pilot"])
    elif strength is not None:
        raise ValueError("paired builder evaluations require their strength checkpoint")
    if identity["code"] != builder_eval.builder_code_identity():
        raise ValueError("paired builder implementation changed")
    allowed = builder_eval.playable_mask(cards, catalog)

    def build(pools, tables):
        pool_counts = sim.pools_to_counts(pools[:, 0], cards.n)
        if ranker is None:
            return model.build(pool_counts, allowed=allowed)
        controls = build_pool_decks(pools, judge, cards)
        decks = []
        for pool, control, table in zip(pool_counts, controls, tables, strict=True):
            candidates = model.candidates(
                pool,
                incumbent=control,
                allowed=allowed,
                scorer=ranker,
                seed=keyed_seed(identity["seed"], "builder", table["id"]),
                steps=identity["refinement_steps"],
            )
            selected, _ = builder_eval.select_build(candidates, ranker)
            decks.append(candidates[selected])
        return np.stack(decks)

    return build, {
        "identity": identity,
        "primary_report": file_digest(primary_path),
        "sensitivity_report": file_digest(sensitivity_path),
    }


# Games depend on the installed engine binary; engine sources edited without a rebuild, and the
# committed tree they came from, are provenance. The same rule keeps the evaluation cache reusable.
PROVENANCE = {"execution/engine_source_sha256", "pilot/engine/base_source_tree"}


def changed_keys(stored, current, path=()):
    """Leaf paths (a/b) whose values differ between two nested identity records."""
    if isinstance(current, dict) and isinstance(stored, dict):
        keys = []
        for name in sorted(set(stored) | set(current)):
            if name not in stored or name not in current:
                keys.append("/".join((*path, name)))
            else:
                keys.extend(changed_keys(stored[name], current[name], (*path, name)))
        return keys
    return [] if stored == current else ["/".join(path)]


def checkpoint_dir_for(out):
    """Checkpoints live under checkpoints/draft/, named after the run: the report's stem, or its
    folder when the report is the generic runs/draft/<run>/report.json."""
    return ROOT / "checkpoints/draft" / (out.parent.name if out.stem == "report" else out.stem)


def save_checkpoint(path, state):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        torch.save(state, f)
    Path(f.name).replace(path)


def add_update_args(ap):
    ap.add_argument("--tables", type=int, default=32)
    ap.add_argument("--train-games", type=int, default=8, help="field games per training draft")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--learner-layout", choices=("padded", "packed"), default="padded")
    ap.add_argument("--skip-forced", action="store_true", help="skip scoring singleton choices without reweighting PPO")


def budget_action(elapsed, slot, budget, checks, update_cost, eval_cost, *, pending, can_update):
    """Choose work that fits the next shared evaluation deadline, without backfilling missed checks."""
    while slot < checks:
        deadline = budget * (slot + 1) / checks
        if can_update and elapsed + update_cost + eval_cost <= deadline:
            return "update", slot
        if pending and elapsed + eval_cost <= deadline:
            return "evaluate", slot
        slot += 1
    return "stop", slot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--benchmark-report", type=Path, required=True, help="completed smart-pilot development comparison")
    ap.add_argument("--out", type=Path, required=True, help="report JSON in runs/draft")
    ap.add_argument("--checkpoint-dir", type=Path, help="defaults to checkpoints/draft/<report stem>")
    ap.add_argument("--init", type=Path, help="trainable seat zero (default: the development incumbent)")
    ap.add_argument("--neighbors", type=Path, help="fixed neighbor weights (default: released human model)")
    ap.add_argument("--kl-reference", type=Path, help="frozen KL reference (default: initial actor)")
    ap.add_argument("--baseline", type=Path, help="frozen evaluation baseline (default: the development incumbent)")
    ap.add_argument("--builder", type=Path, help="independently evaluated deck builder (default: greedy)")
    ap.add_argument("--builder-strength", type=Path, help="strength checkpoint used by the selected builder, if any")
    ap.add_argument("--builder-reports", nargs=2, type=Path, metavar=("SMART", "RAW"), help="paired builder reports")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--budget-seconds", type=float, default=3600)
    ap.add_argument("--target", type=float, help="preselected development win-rate target in [0,1]")
    ap.add_argument("--cache", type=Path, help="shared game cache; defaults to a sibling of the report")
    ap.add_argument("--save-every", type=float, default=900, help="seconds between fixed elapsed checkpoints")
    eval_mode = ap.add_mutually_exclusive_group()
    eval_mode.add_argument("--eval-every", type=int, help="legacy mode: updates between evaluations")
    eval_mode.add_argument(
        "--eval-checks", type=int, help="elapsed development deadlines across the budget (default: 3)"
    )
    ap.add_argument("--eval-reserve-seconds", type=float, help="measured full cold development evaluation allowance")
    ap.add_argument("--update-reserve-seconds", type=float, help="measured complete-update allowance")
    add_weights(ap)
    add_pilot(ap)
    add_update_args(ap)
    args = ap.parse_args()
    if bool(args.builder) != bool(args.builder_reports) or (args.builder_strength and not args.builder):
        ap.error("--builder and --builder-reports must be supplied together")
    if (
        args.tables < 2
        or min(
            args.iters,
            args.train_games,
            args.epochs,
            args.minibatch,
            args.threads,
            args.budget_seconds,
            args.save_every,
            args.eval_every if args.eval_every is not None else 1,
            args.max_moves,
            args.max_turns,
        )
        <= 0
    ):
        ap.error("use positive budgets and counts and at least two tables")
    reserves = (args.update_reserve_seconds, args.eval_reserve_seconds)
    if not all(isfinite(n) for n in (args.budget_seconds, args.save_every)):
        ap.error("budgets must be finite")
    if args.eval_every is None:
        args.eval_checks = 3 if args.eval_checks is None else args.eval_checks
        if args.eval_checks < 1 or any(n is None or not isfinite(n) or n <= 0 for n in reserves):
            ap.error("elapsed evaluation requires positive --update-reserve-seconds and --eval-reserve-seconds")
        if 2 * args.update_reserve_seconds + args.eval_reserve_seconds >= args.budget_seconds:
            ap.error("budget must allow preparation, two complete updates and one evaluation")
    elif any(n is not None for n in reserves):
        ap.error("evaluation and update reserves require elapsed evaluation")
    args.workers = game_workers(ap, args)
    if args.seed < 0 or args.target is not None and not 0 <= args.target <= 1:
        ap.error("invalid seed or win-rate target")
    if args.pilot != "smart-1x2":
        ap.error("training screen must use the same smart pilot as its development control")
    start = monotonic()
    meter = TreeMeter()
    meter.start()
    try:
        train(args, start, meter)
    finally:
        meter.stop()


def train(args, start, meter):
    import torch

    runtime(args.threads)
    torch.manual_seed(args.seed)
    cards, catalog = CardInfo(), Catalog.engine()
    frozen = read_frozen(args.manifest, catalog, benchmark=True)
    benchmark = json.loads(args.benchmark_report.read_text())
    if frozen.manifest["cards"] != cards.names:
        raise ValueError("frozen card order differs from builder catalog")
    if (
        benchmark["status"] != "complete"
        or benchmark["scope"] != "benchmark"
        or benchmark["identity"]["manifest"] != frozen.manifest["id"]
        or benchmark["identity"]["game"]["name"] != "smart-1x2"
    ):
        raise ValueError("train only after a complete smart-pilot development benchmark on this manifest")
    if any(result["engine_errors"] for result in benchmark["scores"].values()):
        raise ValueError("resolve development engine errors before training")
    chosen = benchmark["development_incumbent"]
    paths = released_paths(args)
    model, model_id = load_draft_weights(
        args.init or paths[chosen], cards.n, expected=None if args.init else RELEASED[chosen]
    )
    neighbors, neighbor_id = load_draft_weights(
        args.neighbors or args.human, cards.n, expected=None if args.neighbors else RELEASED["human_model"]
    )
    ref, ref_id = load_draft_weights(
        args.kl_reference or args.init or paths[chosen],
        cards.n,
        expected=None if args.kl_reference or args.init else RELEASED[chosen],
    )
    baseline, baseline_id = load_draft_weights(
        args.baseline or paths[chosen], cards.n, expected=None if args.baseline else RELEASED[chosen]
    )
    judge, judge_id = load_draft_weights(args.judge, cards.n, judge=True, expected=RELEASED["judge_b"])
    play, pilot, execution = pilot_runner(
        args.pilot, args.raw_pilot, workers=args.workers, max_moves=args.max_moves, max_turns=args.max_turns
    )
    builder, builder_id = (
        frozen_builder(args, cards, catalog, frozen.manifest["id"], args.benchmark_report, chosen, judge, pilot)
        if args.builder
        else (None, None)
    )
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint_dir = args.checkpoint_dir or checkpoint_dir_for(args.out)
    last, best = checkpoint_dir / "last.pt", checkpoint_dir / "best.pt"
    identity = {
        "manifest": frozen.manifest["id"],
        "benchmark": file_digest(args.benchmark_report),
        "draft": draft_identity(),
        "actor": model_id,
        "neighbors": neighbor_id,
        "reference": ref_id,
        "baseline": baseline_id,
        "judge": judge_id,
        "builder": builder_id,
        "pilot": pilot,
        "execution": execution,
        "learner": file_digest(__file__),
        "args": {
            key: getattr(args, key)
            for key in (
                "tables",
                "train_games",
                "epochs",
                "minibatch",
                "learner_layout",
                "skip_forced",
                "lr",
                "kl",
                "clip",
                "seed",
                "target",
                "eval_every",
                "eval_checks",
            )
        },
    }
    if args.eval_checks is not None:
        identity["schedule"] = {
            "budget_seconds": args.budget_seconds,
            "update_reserve_seconds": args.update_reserve_seconds,
            "eval_reserve_seconds": args.eval_reserve_seconds,
        }
    history, elapsed, best_score, reached, slot = [], 0.0, None, None, 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        changed = [key for key in changed_keys(state["identity"], identity) if key not in PROVENANCE]
        if changed:
            raise ValueError(f"incompatible Premier training resume: {changed} changed")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        history, elapsed, best_score, reached, slot = (
            state[key] for key in ("history", "elapsed", "best", "time_to_target", "next_eval_slot")
        )
        # Restore the selected checkpoint if interrupted between the last-state and best-state writes.
        if history and history[-1]["selected"]:
            save_checkpoint(best, state["model"])
    elif best.exists() or args.out.exists():
        raise ValueError("training outputs already exist without resumable state")

    def phase(_, f, *a, **kw):
        return f(*a, **kw)

    cache_path = args.cache or args.out.parent / "premier-cache.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def now():
        return elapsed + monotonic() - start

    # The incumbent's development decks never change: draft them once and cache their legs.
    val_tables = frozen.panel("val")
    pools, _ = draft_pools(frozen, "val", val_tables, baseline, neighbors, greedy=True, compact=True)
    control = build_pool_decks(pools, judge, cards) if builder is None else builder(pools, val_tables)
    next_save = args.save_every * (int(elapsed // args.save_every) + 1)

    def next_deadline():
        if args.eval_checks is not None and slot < args.eval_checks:
            return args.budget_seconds * (slot + 1) / args.eval_checks
        return None

    def persist():
        save_checkpoint(
            last,
            {
                "identity": identity,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "history": history,
                "elapsed": now(),
                "best": best_score,
                "time_to_target": reached,
                "next_eval_slot": slot,
            },
        )

    def snapshot(status, **fields):
        atomic_json(
            args.out,
            {
                "status": status,
                "identity": identity,
                "train": history,
                "best_dev_lower_bound": best_score,
                "time_to_target": reached,
                "budget_seconds": args.budget_seconds,
                "peak_tree_rss_mib": meter.peak_mib,
                "elapsed_seconds": now(),
                "next_evaluation_deadline_seconds": next_deadline(),
                "checkpoint": str(last),
                "best_checkpoint": str(best) if best_score is not None else None,
                **fields,
            },
        )

    if not last.exists():
        persist()
    snapshot("running")
    while True:
        i = len(history)
        pending = bool(history and history[-1]["development"] is None)
        can_update = i < args.iters
        if args.eval_checks is None:
            if pending and (i % args.eval_every == 0 or not can_update):
                action = "evaluate"
            else:
                action = "update" if can_update and now() < args.budget_seconds else "stop"
        else:
            old_slot = slot
            action, slot = budget_action(
                now(),
                slot,
                args.budget_seconds,
                args.eval_checks,
                args.update_reserve_seconds,
                args.eval_reserve_seconds,
                pending=pending,
                can_update=can_update,
            )
            if slot != old_slot:
                persist()
        if action == "stop":
            break
        began = now()
        try:
            if action == "update":
                entry = collect_update(
                    frozen, i + 1, model, neighbors, ref, judge, cards, opt, play, args, phase, builder=builder
                )
                entry.update(development=None, elapsed_seconds=now(), update_seconds=now() - began, selected=False)
                history.append(entry)
                persist()
                while entry["elapsed_seconds"] >= next_save:
                    save_checkpoint(checkpoint_dir / f"elapsed-{int(next_save):06d}.pt", model.state_dict())
                    next_save += args.save_every
            else:
                with Cache(cache_path) as cache:
                    dev = evaluate_models(
                        frozen,
                        model,
                        baseline,
                        neighbors,
                        judge,
                        cards,
                        play,
                        control=control,
                        cache=cache,
                        identity=pilot,
                        builder=builder,
                    )
                entry = history[-1]
                finished = now()
                entry.update(
                    development=dev,
                    evaluation_deadline_seconds=next_deadline(),
                    evaluation_started_seconds=began,
                    evaluation_finished_seconds=finished,
                    evaluation_seconds=finished - began,
                )
                if args.eval_checks is not None:
                    slot += 1
                lower, upper = dev["win_bounds"]
                deadline = entry["evaluation_deadline_seconds"]
                valid = entry["trained_tables"] and lower == upper and (deadline is None or finished <= deadline)
                if valid:
                    entry["selected"] = best_score is None or lower > best_score
                    if entry["selected"]:
                        best_score = lower
                    if reached is None and args.target is not None and lower >= args.target:
                        reached = finished
                persist()
                if entry["selected"]:
                    save_checkpoint(best, model.state_dict())
        except EngineGameError as exc:
            snapshot("engine_error", engine_failure={"job": exc.job, "outcome": exc.row})
            raise
        dev = entry["development"]
        shown = "not evaluated" if dev is None else f"dev bounds {dev['win_bounds']}"
        print(f"update {entry['iter']}: {entry['trained_tables']}/{args.tables} complete tables, {shown}", flush=True)
    snapshot("budget_reached" if len(history) < args.iters else "complete")


if __name__ == "__main__":
    main()
