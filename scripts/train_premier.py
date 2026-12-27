"""Train a drafter against a frozen independent Mythic field after development benchmarking."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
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

# isort: split
from bolt.data import ROOT
from bolt.play_arena import Catalog, bootstrap

# isort: split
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
    table_groups,
)

# isort: split
from bolt.premier_data import file_digest, read_frozen

# isort: split
from bolt.sim import PACK, ROUNDS, keyed_seed

POSITIONS = PACK * ROUNDS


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
    frozen,
    iteration,
    model,
    neighbors,
    ref,
    judge,
    cards,
    opt,
    play,
    args,
    phase,
    *,
    compact=True,
    builder=None,
    critic=None,
    tables=None,
    after_collection=None,
    fidelity=None,
):
    import torch

    # isort: split
    from bolt import rl

    if tables is None:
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
        trace_all=critic is not None and critic.privileged,
        compact=compact,
        skip_forced=getattr(args, "skip_forced", False),
    )
    if critic is not None:
        with torch.no_grad():
            log["critic"] = rl.critic_inputs(critic, log, pools, frozen, "train", tables, cards.n)
            log["value"] = critic(log["critic"])
        log.pop("offers", None)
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
    game_stats, fidelity_report, rows = {}, None, None
    if fidelity is None:
        rows = phase("games", play_legs, jobs, play, stats=game_stats, fail_on_error=True)
        kept, rewards, outcomes = training_rewards(rows, tables)
    else:
        kept, rewards, outcomes, fidelity_report = phase(
            "games", sampled_training_returns, tables, jobs, model, log, play, fidelity,
            keyed_seed(args.seed, "fidelity", iteration), game_stats,
        )  # fmt: skip
    if after_collection is not None:
        after_collection(pools, tables, counts, rows)
    learner = None
    if len(kept) >= 2:
        if len(kept) != len(tables):
            index = (torch.as_tensor(kept)[:, None] * POSITIONS + torch.arange(POSITIONS)).flatten()
            log = {key: item[index] for key, item in log.items()}
        if critic is not None:
            log["table"] = torch.arange(len(kept)).repeat_interleave(POSITIONS)
            log["step"] = log["pack_number"].long() * PACK + log["pick_number"]
        learner = phase(
            "learner",
            rl.learn_draft,
            model,
            ref,
            opt,
            log,
            rewards,
            args,
            keyed_seed(args.seed, "learner", iteration),
            critic=critic,
        )
    return {
        "iter": iteration,
        "learner": learner,
        "outcomes": outcomes,
        "attempts": game_stats["played_attempts"],
        "trained_tables": len(kept) if len(kept) >= 2 else 0,
        "excluded_tables": len(tables) - len(kept),
        "game_stats": game_stats,
        "fidelity": fidelity_report,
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
    critic=None,
    position_mean=None,
):
    """Paired development score against the incumbent, whose decks are identical at every evaluation."""
    field = frozen.field("val")
    tables = frozen.panel("val") if tables is None else tables
    arms, values = [], None
    for arm, (policy, fixed) in enumerate(((model, None), (baseline, control))):
        if fixed is None:
            trace = critic is not None and arm == 0
            pools, log = draft_pools(
                frozen,
                "val",
                tables,
                policy,
                neighbors,
                greedy=True,
                compact=True,
                trace_all=trace and critic.privileged,
            )
            if trace:
                import torch

                # isort: split
                from bolt import rl

                with torch.no_grad():
                    features = rl.critic_inputs(critic, log, pools, frozen, "val", tables, cards.n)
                    values = critic(features).reshape(len(tables), POSITIONS).numpy()
            fixed = build_pool_decks(pools, judge, cards) if builder is None else builder(pools, tables)
        arms.append(
            [leg for table, row in zip(tables, fixed, strict=True) for leg in paired_legs(table, deck_ids(row), field)]
        )
    stats = {}
    rows = play_legs(arms[0] + arms[1], play, identity=identity, cache=cache, stats=stats, fail_on_error=True)
    candidate = rows[: len(arms[0])]
    report = score(candidate, rows[len(arms[0]) :], tables) | {"games": stats}
    if values is not None:
        kept, reward, _ = training_rewards(candidate, tables)
        report["critic"] = {
            "tables": len(kept),
            "value_mse_by_pick": ((values[kept] - reward[:, None]) ** 2).mean(0).tolist() if kept else None,
            "position_mean_mse": float(((position_mean - reward) ** 2).mean())
            if kept and position_mean is not None
            else None,
        }
    return report


def clear_decline(current, best, groups):
    """Compare checkpoints to one another on paired tables, not two marginal confidence intervals."""
    effects = {table: (lo - best[table][1], hi - best[table][0]) for table, (lo, hi) in current.items()}
    interval = bootstrap(effects, groups)
    return interval is not None and interval[1] < 0


@dataclass
class PairBuilder:
    model: object
    cards: CardInfo
    judge: object
    allowed: np.ndarray
    ranker: object
    seed: int
    steps: int

    def __call__(self, pools, tables):
        from bolt import builder_eval, sim

        pool_counts = sim.pools_to_counts(pools[:, 0], self.cards.n)
        if self.ranker is None:
            return self.model.build(pool_counts, allowed=self.allowed)
        controls = build_pool_decks(pools, self.judge, self.cards)
        decks = []
        for pool, control, table in zip(pool_counts, controls, tables, strict=True):
            candidates = self.candidates(pool, control, table)
            selected, _ = builder_eval.select_build(candidates, self.ranker)
            decks.append(candidates[selected])
        return np.stack(decks)

    def candidates(self, pool, control, table):
        return self.model.candidates(
            pool,
            incumbent=control,
            allowed=self.allowed,
            scorer=self.ranker,
            seed=keyed_seed(self.seed, "builder", table["id"]),
            steps=self.steps,
        )


def frozen_builder(args, cards, catalog, manifest, benchmark_path, chosen, judge, pilot):
    """Load only a fixed-pool winner evaluated against the same greedy control under both pilots."""
    from bolt import builder_checkpoint, builder_eval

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
    build = PairBuilder(model, cards, judge, allowed, ranker, identity["seed"], identity["refinement_steps"])
    return build, {
        "identity": identity,
        "primary_report": file_digest(primary_path),
        "sensitivity_report": file_digest(sensitivity_path),
    }


def factorial_effects(rows, tables):
    """Pair every leg before subtraction; bound the interaction on the same table groups."""
    b0d0, b1d0, b0d1, b1d1 = (rows[k] for k in ("old", "builder", "drafter", "both"))
    comparisons = {
        "builder": score(b1d0, b0d0, tables),
        "drafter": score(b0d1, b0d0, tables),
        "both": score(b1d1, b0d0, tables),
        "builder_given_new_drafter": score(b1d1, b0d1, tables),
        "drafter_given_new_builder": score(b1d1, b1d0, tables),
    }
    b = comparisons["builder"]["table_effects"]
    new = comparisons["builder_given_new_drafter"]["table_effects"]
    interaction = {k: (new[k][0] - b[k][1], new[k][1] - b[k][0]) for k in b}
    comparisons["interaction"] = {
        "gain_bounds": np.mean(list(interaction.values()), axis=0).tolist(),
        "bootstrap_95": bootstrap(interaction, table_groups(tables)),
        "table_effects": interaction,
    }
    return comparisons


def sampled_training_returns(tables, legs, model, log, play, settings, seed, game_stats):
    import torch

    from bolt import rl

    scorer, pilot_index, mode = settings
    n = len(tables)
    keys = {t["id"]: i for i, t in enumerate(tables)}
    began = monotonic()
    games = [leg["jobs"][0] for leg in legs]
    counts = [np.stack([np.bincount(game[s], minlength=scorer.config["n_cards"]) for game in games]) for s in (0, 1)]
    first = torch.tensor([game[3] for game in games])
    sign = torch.tensor([1 - 2 * leg["seat"] for leg in legs])
    with torch.no_grad():
        logits = scorer(*(torch.as_tensor(v) for v in counts), first, pilot_index)
        prediction = (sign * logits).sigmoid().numpy()
    ixs = np.array([keys[leg["table"]] for leg in legs])
    predicted = np.bincount(ixs, weights=prediction, minlength=n) / np.bincount(ixs, minlength=n)
    overhead = monotonic() - began
    included = np.zeros(n, dtype=bool)
    included[np.random.default_rng(seed).permutation(n)[: (n + 1) // 2]] = True
    prob = float(included.mean())
    selected_legs = legs if mode == "audit" else [leg for leg, i in zip(legs, ixs, strict=True) if included[i]]
    began = monotonic()
    rows = play_legs(selected_legs, play, stats=game_stats, fail_on_error=True)
    seconds = monotonic() - began
    kept, decisive, outcomes = training_rewards(rows, tables)
    observed = np.full(n, np.nan)
    observed[kept] = decisive
    report = {"strategy": mode, "prediction_seconds": overhead, "selected": np.flatnonzero(included).tolist(),
              "probability": prob, "played_seconds": seconds}  # fmt: skip
    if mode == "audit":
        if len(kept) == n:
            correction = rl.corrected_returns(predicted, observed, included, prob)
            report.update(rl.fidelity_diagnostics(model, log, predicted, observed, included, correction, prob, seconds))
        return kept, decisive, outcomes, report
    if len(kept) != int(included.sum()):
        # A capped sampled table is not an observed return. Do not silently turn it into a cheap label.
        return [], np.empty(0), outcomes, report | {"incomplete": True}
    corrected = rl.corrected_returns(predicted, observed, included, prob)
    return list(range(n)), corrected, outcomes, report | {"corrected_mean": float(corrected.mean())}


def paired_arms(tables, field, decks, play, *, identity, cache):
    legs = [
        leg
        for arm in decks.values()
        for table, deck in zip(tables, arm, strict=True)
        for leg in paired_legs(table, deck_ids(deck), field)
    ]
    stats = {}
    played = play_legs(legs, play, identity=identity, cache=cache, fail_on_error=True, stats=stats)
    n = len(played) // len(decks)
    return {k: played[i * n : (i + 1) * n] for i, k in enumerate(decks)}, stats


def evaluate_pair(frozen, tables, old_actor, actor, old_builder, builder, neighbors, play, pilot, cache):
    old_pools = draft_pools(frozen, "val", tables, old_actor, neighbors, greedy=True, compact=True)[0]
    new_pools = old_pools
    if old_actor is not actor:
        new_pools = draft_pools(frozen, "val", tables, actor, neighbors, greedy=True, compact=True)[0]
    decks = {
        "old": old_builder(old_pools, tables),
        "builder": builder(old_pools, tables),
        "drafter": old_builder(new_pools, tables),
        "both": builder(new_pools, tables),
    }
    rows, games = paired_arms(tables, frozen.field("val"), decks, play, identity=pilot, cache=cache)
    return factorial_effects(rows, tables), games


def builder_preferences(frozen, tables, pools, control, frozen_builder, play, pilot, cache):
    """One legal challenger per fixed pool, paired with the frozen builder's actual decision."""
    from bolt import sim

    counts = sim.pools_to_counts(pools[:, 0], frozen_builder.cards.n)
    variants, selected = [], []
    for table, pool, old in zip(tables, counts, control, strict=True):
        proposed = frozen_builder.candidates(pool, old, table)
        challenger = next((deck for key, deck in proposed.items() if key != "incumbent"), old)
        if not np.array_equal(challenger, old):
            selected.append(len(variants))
        variants.append(challenger)
    tables_used = [tables[i] for i in selected]
    if not selected:
        return counts[:0], np.asarray(variants)[:0], np.empty(0), {"different_decks": 0}
    paired, games = paired_arms(
        tables_used,
        frozen.field("train"),
        {"alternatives": [variants[i] for i in selected], "incumbent": control[selected]},
        play,
        identity=pilot,
        cache=cache,
    )
    results = score(paired["alternatives"], paired["incumbent"], tables_used)
    elected = [(i, results["table_effects"][tables[i]["id"]][0]) for i in selected]
    chosen = [(i, delta) for i, delta in elected if delta > 0]
    idx = [i for i, _ in chosen]
    return (
        counts[idx],
        np.asarray(variants)[idx],
        np.asarray([d for _, d in chosen]),
        {
            "different_decks": len(selected),
            "training_decks": len(idx),
            "games": games,
            "table_effects": results["table_effects"],
        },
    )


def fit_builder_preferences(builder, opt, data, args):
    import torch

    pools, targets, gains, report = data
    if len(pools):
        builder.model.train()
        weights = torch.as_tensor(gains / gains.sum(), dtype=torch.float32)
        loss = sum(builder.model.loss(p[None], d[None]) * w for p, d, w in zip(pools, targets, weights, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(builder.model.parameters(), args.builder_grad, error_if_nonfinite=True)
        opt.step()
        builder.model.eval()
    return report


def branch_update(frozen, iteration, actor, neighbors, cards, judge, builder, play, pilot, cache, opt, args):
    import torch

    from bolt import rl, sim

    start = monotonic()
    seed = keyed_seed(args.seed, "branch", iteration)
    ids = [f"branch-{iteration}-{i}" for i in range(args.branch_scan)]
    if args.branch_mode == "late":
        rng = np.random.default_rng(seed)
        source = frozen.histories("train", args.branch_scan, limit=args.branch_scan, rng=rng)
        history_ids, offers, actions = next(source)
        offers, actions = torch.as_tensor(offers), torch.as_tensor(actions)
        lower, upper = sim.late_replay_boundary(), POSITIONS - 1
    else:
        training = frozen.training_tables(args.seed, ids, args.train_games)
        _, log = draft_pools(frozen, "train", training, actor, neighbors, greedy=True, compact=True)
        offers, actions = log["pack"].reshape(len(training), POSITIONS, -1), log["action"].reshape(len(training), -1)
        history_ids = ids
        # Prefixes in packs 1 and 2 admit multiple unopened sealed-round worlds with the same visible prefix.
        lower, upper = 0, (ROUNDS - 1) * PACK
    candidates = rl.branch_candidates(actor, offers, actions, lower, upper, args.branch_prefixes, seed)
    targets, score_rows = [], []
    game_attempts = 0
    for ordinal, (kind, i, step, options, gap) in enumerate(candidates):
        tables = frozen.training_tables(
            seed, [f"branch-world-{iteration}-{ordinal}-{j}" for j in range(args.branch_worlds)], args.train_games
        )
        if args.branch_mode == "late":
            branch = sim.replay_late(actor, offers[i], actions[i], step, options)
            # Draft one continuation for each action; only the field schedule changes across worlds.
            a_decks, b_decks = branch[0:1].expand(len(tables), -1, -1), branch[1:2].expand(len(tables), -1, -1)
        else:
            base = training[i]
            r = step // PACK
            tables = [
                t
                | {
                    "packs": base["packs"][: r + 1] + t["packs"][r + 1 :],
                    "draft_seed": base["seed"],
                    "sources": sorted(set(base["sources"] + t["sources"])),
                }
                for t in tables
            ]
            prefix = torch.full((2 * len(tables), POSITIONS), -1, dtype=torch.long)
            prefix[:, :step] = actions[i, :step]
            prefix[: len(tables), step], prefix[len(tables) :, step] = options
            forks, replay = draft_pools(
                frozen, "train", tables * 2, actor, neighbors, greedy=True, compact=True, forced_prefix=prefix
            )
            witnessed = replay["pack"].reshape(len(prefix), POSITIONS, -1)[:, : step + 1]
            if not torch.equal(witnessed, offers[i, None, : step + 1].expand_as(witnessed)):
                raise ValueError("simulated branch did not preserve the visible prefix")
            a_decks, b_decks = forks.chunk(2, dim=0)
        if builder is None:
            left, right = build_pool_decks(a_decks, judge, cards), build_pool_decks(b_decks, judge, cards)
        else:
            left, right = builder(a_decks, tables), builder(b_decks, tables)
        different = np.flatnonzero((left != right).any(1))
        bounds_by_world = np.zeros((len(tables), 2))
        if len(different):
            panel = [tables[j] for j in different]
            paired, stats = paired_arms(
                panel, frozen.field("train"), {"a": left[different], "b": right[different]},
                play, identity=pilot, cache=cache,
            )  # fmt: skip
            effect = score(paired["a"], paired["b"], panel)
            bounds_by_world[different] = [effect["table_effects"][t["id"]] for t in panel]
            game_attempts += stats["played_attempts"]
        lo, hi = bounds_by_world.mean(0)
        targets.append(lo if lo > 0 else hi if hi < 0 else 0.0)
        score_rows.append({
            "source": str(history_ids[i]), "step": step, "kind": kind, "margin": gap, "actions": options,
            "gain_bounds": [lo, hi], "world_effects": bounds_by_world.tolist(), "identical_decks": len(tables) - len(different),
        })  # fmt: skip
    loss = rl.learn_branch_preferences(
        actor, opt, offers, actions, [row[1] for row in candidates], [row[2] for row in candidates],
        [row[3] for row in candidates], targets, args.branch_weight,
    )  # fmt: skip
    return {"loss": loss, "pairs": score_rows, "played_attempts": game_attempts, "seconds": monotonic() - start}


class PairBudgetReached(Exception):
    """The current pair batch cannot be completed within the shared budget."""


def compare_schedules(args, identity, frozen, model, cards, catalog, builder, neighbors, play, pilot):
    """One common completed development comparison of the three preselected schedule outputs."""
    from bolt import builder_checkpoint

    roles = ("fixed", "alternating", "joint")
    reports = [json.loads(p.read_text()) for p in args.pair_compare]
    shared = ("manifest", "benchmark", "actor", "neighbors", "reference", "baseline", "judge", "builder", "pilot")
    settings = ("tables", "train_games", "capacity", "critic", "gae_lambda", "epochs", "minibatch",
                "learner_layout", "skip_forced", "lr", "kl", "clip", "seed")  # fmt: skip
    if args.out.exists():
        raise ValueError("use a new pair comparison output")
    if reports[1]["identity"].get("pair", {}).keys() != reports[2]["identity"].get("pair", {}).keys() or any(
        reports[1]["identity"]["pair"][key] != reports[2]["identity"]["pair"][key]
        for key in reports[1]["identity"]["pair"].keys() - {"schedule"}
    ):
        raise ValueError("pair schedule experiments must have the same optimizer and screen settings")
    tables = frozen.panel("val")
    arms, provenance = {}, {}
    for name, source, report in zip(roles, args.pair_compare, reports, strict=True):
        recorded = report["identity"]
        if (
            report["status"] not in {"complete", "budget_reached", "development_gate", "development_decline"}
            or report.get("schedule", "fixed") != name
            or report["budget_seconds"] != args.budget_seconds
            or any(identity[k] != recorded[k] for k in shared)
            or any(identity["args"][k] != recorded["args"][k] for k in settings)
        ):
            raise ValueError("schedule comparison requires matching elapsed budgets, conditions, and initial models")
        if name == "fixed":
            path, digest = report["best_checkpoint"], report["best_checkpoint_sha256"]
            picks = (
                model
                if path is None
                else load_draft_weights(Path(path), cards.n, expected=digest, names=cards.names)[0]
            )
            builds = builder
        else:
            pair = report["last_validated_pair"]
            drafter, deck_model = pair["drafter"], pair["builder"]
            picks, _ = load_draft_weights(Path(drafter["file"]), cards.n, expected=drafter["sha256"], names=cards.names)
            trained_builder, info = builder_checkpoint.load(deck_model["file"], "builder", cards, catalog)
            if deck_model["sha256"] != info["sha256"]:
                raise ValueError("selected builder changed after the pair report")
            builds = replace(builder, model=trained_builder)
        pools, _ = draft_pools(frozen, "val", tables, picks, neighbors, greedy=True, compact=True)
        arms[name] = builds(pools, tables)
        provenance[name] = {"report_sha256": file_digest(source), "elapsed_seconds": report["elapsed_seconds"]}
    cache_path = args.cache or args.out.parent / "premier-cache.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with Cache(cache_path) as cache:
        played, games = paired_arms(tables, frozen.field("val"), arms, play, identity=pilot, cache=cache)
    effects = {
        "alternating_over_fixed": score(played["alternating"], played["fixed"], tables),
        "joint_over_fixed": score(played["joint"], played["fixed"], tables),
        "joint_over_alternating": score(played["joint"], played["alternating"], tables),
    }
    winner = "fixed"
    if effects["alternating_over_fixed"]["development_gain_supported"]:
        winner = "alternating"
    if all(effects[k]["development_gain_supported"] for k in ("joint_over_fixed", "joint_over_alternating")):
        winner = "joint"
    atomic_json(
        args.out,
        {
            "status": "complete",
            "identity": identity,
            "sources": provenance,
            "effects": effects,
            "games": games,
            "development_winner": winner,
        },
    )


def pair_experiment(
    args, start, meter, identity, checkpoint_dir, frozen, model, neighbors, ref, judge, cards, catalog, play,
    pilot, builder, opt, critic,
):  # fmt: skip
    import torch

    from bolt import builder_checkpoint

    if args.out.exists() or checkpoint_dir.exists():
        raise ValueError("use new output and checkpoint paths for a paired experiment")
    checkpoint_dir.mkdir(parents=True)
    deadline = start + args.budget_seconds
    manifest = frozen.manifest["id"]
    schedule = args.pair_schedule
    history = []

    def finish(status):
        atomic_json(
            args.out,
            {
                "status": status,
                "identity": identity,
                "schedule": schedule,
                "budget_seconds": args.budget_seconds,
                "elapsed_seconds": monotonic() - start,
                "peak_tree_rss_mib": meter.peak_mib,
                "rounds": history,
                "last_validated_pair": selected,
            },
        )

    def save_pair(name, actor, builds):
        path = checkpoint_dir / name
        save_checkpoint(path / "drafter.pt", actor.state_dict())
        builder_checkpoint.save(
            path / "builder.pt", builds.model, "builder", cards, catalog,
            provenance={"premier": manifest, "scope": frozen.manifest["scope"], "pair": name, "schedule": schedule},
        )  # fmt: skip
        return {
            k: {"file": str(path / f"{k}.pt"), "sha256": file_digest(path / f"{k}.pt")} for k in ("drafter", "builder")
        }

    def check_budget():
        if monotonic() >= deadline:
            raise PairBudgetReached

    def bounded_play(jobs):
        check_budget()
        return play(jobs)

    def phase(_, operation, *values, **options):
        check_budget()
        return operation(*values, **options)

    def screen(round_no, label):
        ids = [f"pair-{round_no}-{label}-{i}" for i in range(args.pair_dev_tables)]
        return frozen.development_tables(args.seed, ids, args.pair_dev_deals)

    selected = save_pair("initial", model, builder)
    cache_path = args.cache or args.out.parent / "premier-cache.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    bopt = torch.optim.AdamW(builder.model.parameters(), lr=args.builder_lr)
    finish("running")
    try:
        with Cache(cache_path) as cache:
            for iteration in range(1, args.iters + 1):
                check_budget()
                began = monotonic()
                previous = selected
                incumbent, old_builder = deepcopy(model), replace(builder, model=deepcopy(builder.model))
                row = {"round": iteration, "collection_pair": previous}

                def learn_builder(pools, tables, control, collection=old_builder):
                    data = builder_preferences(frozen, tables, pools, control, collection, bounded_play, pilot, cache)
                    check_budget()
                    return fit_builder_preferences(builder, bopt, data, args)

                if schedule == "alternating":
                    builder_tables = frozen.training_tables(
                        args.seed, [f"pair-builder-{iteration}-{i}" for i in range(args.tables)], args.train_games
                    )
                    pools, _ = draft_pools(
                        frozen, "train", builder_tables, model, neighbors, greedy=False, compact=True
                    )
                    row["builder_train"] = learn_builder(pools, builder_tables, old_builder(pools, builder_tables))
                    builder_dev, games = evaluate_pair(
                        frozen, screen(iteration, "builder"), model, model, old_builder, builder, neighbors,
                        bounded_play, pilot, cache,
                    )  # fmt: skip
                    row["builder_screen"] = {"score": builder_dev["builder"], "games": games}
                    if not builder_dev["builder"]["development_gain_supported"]:
                        row.update(accepted=False, elapsed_seconds=monotonic() - start, reason="builder_screen")
                        history.append(row)
                        finish("development_gate")
                        return
                    row["actor_collection_builder"] = save_pair(f"round-{iteration}-builder-turn", model, builder)[
                        "builder"
                    ]
                    after = None
                    actor_builder = builder
                else:

                    def after(pools, tables, control, outcomes, entry=row, learn=learn_builder):
                        entry["builder_train"] = learn(pools, tables, control)

                    actor_builder = old_builder
                actor_tables = frozen.training_tables(
                    args.seed, [f"pair-actor-{iteration}-{i}" for i in range(args.tables)], args.train_games
                )
                row["actor_train"] = collect_update(
                    frozen, iteration, model, neighbors, ref, judge, cards, opt, bounded_play, args, phase,
                    builder=actor_builder, critic=critic, tables=actor_tables, after_collection=after,
                )  # fmt: skip
                effects, games = evaluate_pair(
                    frozen, screen(iteration, "factorial"), incumbent, model, old_builder, builder, neighbors,
                    bounded_play, pilot, cache,
                )  # fmt: skip
                check_budget()
                candidate = save_pair(f"round-{iteration}", model, builder)
                accepted = bool(row["actor_train"]["trained_tables"] and effects["both"]["development_gain_supported"])
                if schedule == "alternating":
                    accepted &= (
                        effects["builder"]["development_gain_supported"]
                        and effects["drafter"]["development_gain_supported"]
                    )
                row.update(
                    effects=effects, games=games, accepted=accepted, candidate=candidate,
                    elapsed_seconds=monotonic() - start, round_seconds=monotonic() - began,
                )  # fmt: skip
                history.append(row)
                if not accepted:
                    finish("development_gate")
                    return
                selected = candidate
                finish("running")
    except PairBudgetReached:
        finish("budget_reached")
        return
    except EngineGameError:
        finish("engine_error")
        raise
    finish("complete")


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
    pair_mode = ap.add_mutually_exclusive_group()
    pair_mode.add_argument("--pair-schedule", choices=("alternating", "joint"))
    pair_mode.add_argument("--pair-compare", nargs=3, type=Path, metavar=("FIXED", "ALTERNATING", "JOINT"))
    ap.add_argument("--pair-dev-tables", type=int, default=32)
    ap.add_argument("--pair-dev-deals", type=int, default=4)
    ap.add_argument("--builder-lr", type=float, default=3e-4)
    ap.add_argument("--builder-grad", type=float, default=1.0)
    ap.add_argument("--branch-mode", choices=("late", "table"))
    ap.add_argument("--branch-prefixes", type=int, default=4)
    ap.add_argument("--branch-worlds", type=int, default=2)
    ap.add_argument("--branch-scan", type=int, default=8)
    ap.add_argument("--branch-weight", type=float, default=0.5)
    ap.add_argument("--fidelity", choices=("audit", "train"))
    ap.add_argument("--reward-scorer", type=Path)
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
    ap.add_argument("--capacity", choices=("full", "residual", "last-block"), default="full")
    ap.add_argument("--critic", choices=("none", "visible", "privileged"), default="none")
    ap.add_argument("--gae-lambda", type=float, default=1.0)
    args = ap.parse_args()
    if not 0 <= args.gae_lambda <= 1 or (args.critic == "none" and args.gae_lambda != 1):
        ap.error("--gae-lambda must be in [0,1] and requires a critic when below 1")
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
    if bool(args.fidelity) != bool(args.reward_scorer):
        ap.error("multi-fidelity experiments require a frozen --reward-scorer and --fidelity")
    if sum(map(bool, (args.fidelity, args.branch_mode, args.pair_schedule, args.pair_compare))) > 1:
        ap.error("screen changes to reward, branching, and update schedules independently")
    if (
        args.branch_mode
        and min(args.branch_prefixes, args.branch_scan, args.branch_worlds - 1, args.branch_weight) <= 0
    ):
        ap.error("branching needs positive prefix and sample settings and at least two worlds")
    if not all(isfinite(n) for n in (args.budget_seconds, args.save_every)):
        ap.error("budgets must be finite")
    if args.pair_schedule or args.pair_compare:
        if not args.builder or min(args.pair_dev_tables, args.pair_dev_deals, args.builder_grad, args.builder_lr) <= 0:
            ap.error(
                "pair experiments need an independently qualified builder and positive screen and optimizer settings"
            )
        if args.eval_every or args.eval_checks or any(n is not None for n in reserves):
            ap.error("pair experiments evaluate after each completed round")
    elif args.eval_every is None:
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
        args.init or paths[chosen], cards.n, expected=None if args.init else RELEASED[chosen], names=cards.names
    )
    neighbors, neighbor_id = load_draft_weights(
        args.neighbors or args.human,
        cards.n,
        expected=None if args.neighbors else RELEASED["human_model"],
        names=cards.names,
    )
    ref, ref_id = load_draft_weights(
        args.kl_reference or args.init or paths[chosen],
        cards.n,
        expected=None if args.kl_reference or args.init else RELEASED[chosen],
        names=cards.names,
    )
    baseline, baseline_id = load_draft_weights(
        args.baseline or paths[chosen],
        cards.n,
        expected=None if args.baseline else RELEASED[chosen],
        names=cards.names,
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
    if args.capacity != "full":
        model.configure_updates(args.capacity)
    else:
        model.requires_grad_(True)
    critic = None
    parameters = [p for p in model.parameters() if p.requires_grad]
    if args.critic != "none":
        from bolt import rl

        critic = rl.DraftCritic(cards.n, privileged=args.critic == "privileged")
        parameters.extend(critic.parameters())
    opt = torch.optim.Adam(parameters, lr=args.lr)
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
        "learner": {
            "trainer": file_digest(__file__),
            "ppo": file_digest(ROOT / "src/bolt/rl.py"),
        },
        "args": {
            key: getattr(args, key)
            for key in (
                "tables",
                "train_games",
                "epochs",
                "minibatch",
                "learner_layout",
                "skip_forced",
                "capacity",
                "critic",
                "gae_lambda",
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
    fidelity = None
    if args.fidelity:
        from bolt import builder_checkpoint, play_arena

        scorer, scorer_id = builder_checkpoint.load(args.reward_scorer, "strength", cards, catalog)
        if (
            scorer_id["provenance"]["premier"] != frozen.manifest["id"]
            or scorer_id["provenance"]["scope"] != "benchmark"
        ):
            raise ValueError("reward scorer must be trained on earlier outcomes from this freeze")
        pilot_id = scorer.config["pilots"].index(play_arena.fingerprint(pilot))
        identity["fidelity"] = {"mode": args.fidelity, "scorer": scorer_id, "pilot_index": pilot_id}
        fidelity = scorer, pilot_id, args.fidelity
    if args.branch_mode:
        identity["branch"] = {k: getattr(args, k) for k in (
            "branch_mode", "branch_prefixes", "branch_scan", "branch_worlds", "branch_weight"
        )}  # fmt: skip
    if args.pair_compare:
        compare_schedules(args, identity, frozen, model, cards, catalog, builder, neighbors, play, pilot)
        return
    if args.pair_schedule:
        identity["pair"] = {
            "schedule": args.pair_schedule,
            "tables": args.pair_dev_tables,
            "deals": args.pair_dev_deals,
            "builder_lr": args.builder_lr,
            "builder_grad": args.builder_grad,
        }
        pair_experiment(
            args, start, meter, identity, checkpoint_dir, frozen, model, neighbors, ref, judge, cards, catalog, play,
            pilot, builder, opt, critic,
        )  # fmt: skip
        return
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
        if critic is not None:
            critic.load_state_dict(state["critic"])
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
    val_groups = table_groups(val_tables)
    control_pools = draft_pools(frozen, "val", val_tables, baseline, neighbors, greedy=True, compact=True)[0]
    control = build_pool_decks(control_pools, judge, cards) if builder is None else builder(control_pools, val_tables)
    del control_pools
    declines = next((row["declines"] for row in reversed(history) if "declines" in row), 0)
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
                "critic": critic.state_dict() if critic is not None else None,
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
                "best_checkpoint_sha256": file_digest(best) if best_score is not None else None,
                **fields,
            },
        )

    if not last.exists():
        persist()
    snapshot("running")
    while declines < 2:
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
                    frozen,
                    i + 1,
                    model,
                    neighbors,
                    ref,
                    judge,
                    cards,
                    opt,
                    play,
                    args,
                    phase,
                    builder=builder,
                    critic=critic,
                    **({"fidelity": fidelity} if fidelity is not None else {}),
                )
                if args.branch_mode:
                    with Cache(cache_path) as cache:
                        entry["branch"] = branch_update(
                            frozen, i + 1, model, neighbors, cards, judge, builder, play, pilot, cache, opt, args
                        )
                entry.update(development=None, elapsed_seconds=now(), update_seconds=now() - began, selected=False)
                history.append(entry)
                persist()
                while entry["elapsed_seconds"] >= next_save:
                    save_checkpoint(checkpoint_dir / f"elapsed-{int(next_save):06d}.pt", model.state_dict())
                    next_save += args.save_every
            else:
                position_mean = None
                if critic is not None:
                    count = sum(row["trained_tables"] for row in history)
                    if count:
                        position_mean = (
                            sum(row["win_rate"] * row["trained_tables"] for row in history if row["trained_tables"])
                            / count
                        )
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
                        critic=critic,
                        position_mean=position_mean,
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
                        declines = 0
                    else:
                        incumbent = next(row["development"] for row in reversed(history) if row["selected"])
                        declines = (
                            declines + 1
                            if clear_decline(dev["table_effects"], incumbent["table_effects"], val_groups)
                            else 0
                        )
                    entry["declines"] = declines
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
    status = "development_decline" if declines >= 2 else "budget_reached" if len(history) < args.iters else "complete"
    snapshot(status)


if __name__ == "__main__":
    main()
