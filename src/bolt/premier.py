"""Replay, cache, and score paired Premier Draft field games."""

import json
import os
import sqlite3
import subprocess
import threading
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .play_arena import bootstrap, fingerprint
from .sim import keyed_seed

# SHA-256 published with https://github.com/AdamLiscia/bolt-the-bird/releases/tag/v0.3.0.
RELEASED = {
    "human_model": "fe4bb18c8cdfc9d88ec780cd1d24c9271a93e462569987318ce91aa005327e11",
    "bot_ppo": "07f3cebc5c395a3e0a6a41b4b6e6df908f325ec0a80b58167be64d82e83951b4",
    "bot_ppo_scratch": "5870e36d7202a762c7b4454a4076fbc9bb03724404f610fd384978077e0dfd10",
    "judge_b": "39a45fab7ad43722313862341d8202b24edc574fc84e7acf14e993a287a6292a",
}
SERVICE = "bot_ppo"
PILOT_V3 = "0bad94ba7e664028398a6edd08b949ca5f5262f55bb3d8bc676b0fa726d2670e"
RETRIES = 3
OUTCOMES = frozenset(("p0", "p1", "draw", "move_cap", "turn_cap", "error"))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def tree_rss_mib():
    """Resident memory of this process and everything under it, summed the way the guard does."""
    parents, rss = {}, {}
    table = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], text=True)
    for pid, ppid, kb in (line.split() for line in table.splitlines()):
        parents[int(pid)], rss[int(pid)] = int(ppid), int(kb)
    total, frontier = 0, [os.getpid()]
    while frontier:
        pid = frontier.pop()
        total += rss.get(pid, 0)
        frontier += [child for child, parent in parents.items() if parent == pid]
    return total / 1024


class TreeMeter(threading.Thread):
    """Samples the process tree so reports can state the peak memory a run actually needed."""

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.peak_mib, self.halt = interval, 0.0, threading.Event()

    def run(self):
        while not self.halt.wait(self.interval):
            self.peak_mib = max(self.peak_mib, tree_rss_mib())

    def stop(self):
        self.halt.set()
        self.peak_mib = max(self.peak_mib, tree_rss_mib())
        return self.peak_mib


class Cache:
    """Persist completed drafts and individual game attempts across guarded restarts."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def get(self, key):
        row = self.db.execute("SELECT payload FROM cache WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, rows):
        with self.db:
            self.db.executemany("INSERT INTO cache VALUES (?, ?)", ((key, json.dumps(row)) for key, row in rows))


def paired_legs(table, own, field, *, both_starts=True):
    """Candidate deck changes; shuffled physical seats and openers stay matched across policies."""
    for deal, opp in enumerate(table["deals"]):
        seat = keyed_seed(table["seed"], "seat", deal) % 2
        opener = keyed_seed(table["seed"], "play-draw", deal) % 2
        decks = (own, field[opp]) if seat == 0 else (field[opp], own)
        for first in (opener, 1 - opener) if both_starts else (opener,):
            jobs = []
            for attempt in range(RETRIES + 1):
                # Each retry is a different deal, but matches the other arm's corresponding attempt.
                seed = keyed_seed(table["seed"], "game", deal, attempt)
                shuffles = tuple(keyed_seed(table["seed"], "shuffle", deal, s, attempt) for s in range(2))
                jobs.append((*decks, seed, first, shuffles))
            yield {
                "table": table["id"],
                "deal": deal,
                "opponent": opp,
                "seat": seat,
                "on_play": first == seat,
                "jobs": jobs,
            }


class EngineGameError(RuntimeError):
    """A played job cannot be scored under the current engine."""

    def __init__(self, job, row):
        self.job, self.row = job, row
        super().__init__(row.get("error", "engine game failed"))


def play_legs(legs, play, *, identity=None, cache=None, batch=32, on_batch=None, stats=None, fail_on_error=False):
    """Retry genuine draws only. Never reuse failed engine attempts."""
    if stats is not None:
        stats.update(legs=len(legs), played_attempts=0, cache_hits=0, duplicate_attempts=0, played_batches=0)
    histories = [[] for _ in legs]
    seen = {}
    pending = list(range(len(legs)))
    for attempt in range(RETRIES + 1):
        jobs = {}
        keys = {}
        for i in pending:
            job = legs[i]["jobs"][attempt]
            key = fingerprint(["premier-game-v1", identity, job])
            keys[i] = key
            if key not in seen and key not in jobs:
                row = None if cache is None else cache.get(key)
                if row is None:
                    jobs[key] = job
                else:
                    if fail_on_error and row["result"] == "error":
                        raise EngineGameError(job, row)
                    seen[key] = row
                    if stats is not None:
                        stats["cache_hits"] += 1
            elif stats is not None:
                stats["duplicate_attempts"] += 1
        job_keys = list(jobs)
        for start in range(0, len(job_keys), batch):
            group = job_keys[start : start + batch]
            inputs = [jobs[key] for key in group]
            results = list(play(inputs))
            rows = [(key, row) for key, row in zip(group, results, strict=True)]
            if any(row["result"] not in OUTCOMES for _, row in rows):
                raise ValueError("unknown engine outcome")
            if stats is not None:
                stats["played_attempts"] += len(results)
                stats["played_batches"] += 1
            if fail_on_error:
                for job, row in zip(inputs, results, strict=True):
                    if row["result"] == "error":
                        raise EngineGameError(job, row)
            if cache is not None:
                cache.put((key, row) for key, row in rows if row["result"] != "error")
            seen.update(rows)
            if on_batch is not None:
                on_batch(inputs, results)
        for i in pending:
            key = keys[i]
            histories[i].append({"key": key, **seen[key]})
        pending = [i for i in pending if histories[i][-1]["result"] == "draw"]
        if not pending:
            break
    return [{**row, "attempts": history} for row, history in zip(legs, histories, strict=True)]


def bounds(row):
    result = row["attempts"][-1]["result"]
    if result not in ("p0", "p1"):
        return 0.0, 1.0
    win = float(result == f"p{row['seat']}")
    return win, win


def table_groups(tables):
    parent = {t["id"]: t["id"] for t in tables}
    seen = {}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for table in tables:
        for source in table["sources"]:
            parent[root(table["id"])] = root(seen.setdefault(source, table["id"]))
    groups = defaultdict(list)
    for key in parent:
        groups[root(key)].append(key)
    return list(groups.values())


def _table_bounds(rows):
    by_table = defaultdict(list)
    for table, pair in rows:
        by_table[table].append(pair)
    return {key: tuple(np.mean(pairs, axis=0).tolist()) for key, pairs in by_table.items()}


def score(rows, reference, tables, *, targets=(0.01, 0.02)):
    """Equal weight per table, with conservative effect bounds for incomplete pairs."""
    values, effects = [], []
    outcomes = Counter()
    expected = {
        (table["id"], i, opp, start)
        for table in tables
        for i, opp in enumerate(table["deals"])
        for start in (False, True)
    }
    for cand, control in zip(rows, reference, strict=True):
        coords = ("table", "deal", "opponent", "seat", "on_play")
        if any(cand[k] != control[k] for k in coords):
            raise ValueError("candidate and control legs are not paired")
        key = (cand["table"], cand["deal"], cand["opponent"], cand["on_play"])
        if key not in expected:
            raise ValueError("duplicate or unexpected Premier leg")
        expected.remove(key)
        lo, hi = bounds(cand)
        ref_lo, ref_hi = bounds(control)
        same = cand["attempts"][-1]["key"] == control["attempts"][-1]["key"]
        values.append((cand["table"], (lo, hi)))
        effects.append((cand["table"], (0.0, 0.0) if same else (lo - ref_hi, hi - ref_lo)))
        outcomes[cand["attempts"][-1]["result"]] += 1
    table_values = _table_bounds(values)
    table_effects = _table_bounds(effects)
    groups = table_groups(tables)
    if expected or not table_effects:
        raise ValueError("missing paired legs")
    win_lo, win_hi = np.mean(list(table_values.values()), axis=0).tolist()
    effect_lo, effect_hi = np.mean(list(table_effects.values()), axis=0).tolist()
    sd, upper_sd = None, None
    if len(table_effects) > 1:
        lo, hi = np.array(list(table_effects.values())).T
        if np.array_equal(lo, hi):
            sd = upper_sd = float(lo.std(ddof=1))
        else:
            # The sample mean minimizes squared distance. Using any fixed center and each
            # interval's farther endpoint bounds the variance without imputing capped legs.
            center = (lo + hi).mean() / 2
            upper_sd = float(np.sqrt(np.maximum((lo - center) ** 2, (hi - center) ** 2).sum() / (len(lo) - 1)))
    ci = bootstrap(table_effects, groups)
    engine_errors = sum(r["attempts"][-1]["result"] == "error" for arm in (rows, reference) for r in arm)
    return {
        "outcomes": dict(outcomes),
        "legs": len(rows),
        "independent_groups": len(groups),
        "win_rate": win_lo if win_lo == win_hi else None,
        "win_bounds": [win_lo, win_hi],
        "gain": effect_lo if effect_lo == effect_hi else None,
        "gain_bounds": [effect_lo, effect_hi],
        "bootstrap_95": ci,
        "table_effects": table_effects,
        "paired_table_sd": sd,
        "paired_table_sd_upper": upper_sd,
        # Independent source groups needed for roughly 80% power at a two-sided 5% level,
        # for a +1 point promotion margin and the plan's +2 point example.
        "independent_groups_for_80_percent_power": {
            f"{t:g}": None if not upper_sd else ceil((2.8 * upper_sd / t) ** 2) for t in targets
        },
        "development_gain_supported": effect_lo >= 0.01 and ci is not None and ci[0] > 0 and not engine_errors,
        "engine_errors": engine_errors,
    }


def confirmation_endpoint(scores, endpoint, groups):
    """Conservative bounds include every attempted leg; a bad sensitivity keeps the incumbent."""
    primary = scores["primary"]
    margin = 0.0 if endpoint == "stronger" else -0.01
    interval = primary["bootstrap_95"]
    failures = []
    if primary["independent_groups"] != groups or interval is None or interval[0] <= margin:
        failures.append("powered primary interval did not clear its precommitted margin")
    if endpoint == "stronger" and primary["gain_bounds"][0] < 0.01:
        failures.append("conservative observed improvement was below one percentage point")
    if any(row["engine_errors"] for row in scores.values()):
        failures.append("engine errors")
    for name in ("smart", "contested", "worst_decile"):
        if scores[name]["gain_bounds"][0] < -0.01:
            failures.append(f"{name} could reverse the decision")
    return {"decision": "eligible" if not failures else "retain_incumbent", "failures": failures}


def variance_components(wins, *, draft_seconds, game_seconds, draws=2000, seed=0):
    """Between-deck variance B and within-deck variance W from equal, independent games per deck.

    Splitting each deck's games in half gives B as the covariance of the half means, which needs
    no correction for game noise, and W from the mean squared half difference. Drafts cost C and
    games c, so an hour buys 3600 / (C + g c) drafts whose mean win rate has variance
    (B + W / g) (C + g c) / 3600, smallest at g = sqrt(C W / (c B)). Intervals resample decks.
    """
    wins = np.asarray(wins, dtype=float)
    decks, games = wins.shape
    if decks < 3 or games < 4 or games % 2 or draft_seconds <= 0 or game_seconds <= 0:
        raise ValueError("need at least three decks, an even number of games, and positive costs")
    half = games // 2

    def components(rows):
        first, second = rows[:, :half].mean(1), rows[:, half:].mean(1)
        return float(np.cov(first, second, ddof=1)[0, 1]), float(half * np.mean((first - second) ** 2) / 2)

    def correlation(first, second):
        return float(np.corrcoef(first, second)[0, 1]) if first.std() and second.std() else None

    def allocation(between, within):
        return (draft_seconds * within / (game_seconds * between)) ** 0.5 if between > 0 else None

    between, within = components(wins)
    rng = np.random.default_rng(seed)
    resampled = np.array([components(wins[rng.integers(decks, size=decks)]) for _ in range(draws)])
    low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
    optimal = [g for b, w in resampled if (g := allocation(b, w)) is not None]
    halves = correlation(wins[:, :half].mean(1), wins[:, half:].mean(1))
    return {
        "decks": decks,
        "games_per_deck": games,
        "mean_win_rate": float(wins.mean()),
        "between_deck_variance": between,
        "within_deck_variance": within,
        "between_interval_95": [float(low[0]), float(high[0])],
        "within_interval_95": [float(low[1]), float(high[1])],
        "between_indistinguishable_from_zero": bool(low[0] <= 0),
        # Agreement between two independent g-game means of the same deck: B / (B + W / g).
        "split_half": {
            str(g): {
                "games_per_half": g,
                "observed": correlation(wins[:, :g].mean(1), wins[:, g : 2 * g].mean(1)),
                "predicted": between / (between + within / g) if between + within / g > 0 else None,
            }
            for g in (1, 2, 4, 8, 16)
            if g <= half
        },
        # Spearman-Brown: the reliability of a deck's full mean from the agreement of its halves.
        "deck_mean_reliability": 2 * halves / (1 + halves) if halves is not None and halves > -1 else None,
        "draft_seconds": draft_seconds,
        "game_seconds": game_seconds,
        "games_per_draft": allocation(between, within) if low[0] > 0 else None,
        "games_per_draft_interval_95": [float(np.percentile(optimal, 2.5)), float(np.percentile(optimal, 97.5))]
        if optimal
        else None,
        "hour_sd_by_games_per_draft": {
            str(g): float(np.sqrt((between + within / g) * (draft_seconds + g * game_seconds) / 3600))
            for g in (1, 2, 4, 8, 16, 32, 64)
            if g <= half
        },
    }


def draft_pools(
    frozen, split, tables, model, neighbors, *, greedy, trace_all=False, compact=False, skip_forced=False,
    forced_prefix=None,
):  # fmt: skip
    from .sim import FOUNDATIONS, run_tables

    return run_tables(
        None,
        len(tables),
        model,
        neighbors,
        "cpu",
        None,
        seat0_greedy=greedy,
        opening=frozen.packs(split)[np.asarray([table["packs"] for table in tables])],
        table_seeds=[table.get("draft_seed", table["seed"]) for table in tables],
        trace_all=trace_all,
        compact=compact,
        skip_forced=skip_forced,
        forced_prefix=forced_prefix,
        layout=getattr(frozen, "layout", FOUNDATIONS),
    )


def build_pool_decks(pools, judge, cards):
    from .deckbuild import build_decks
    from .sim import pools_to_counts

    pool_counts = pools_to_counts(pools[:, 0], cards.n)
    decks, _, _ = build_decks(pool_counts, judge, cards, "cpu")
    if not (decks.sum(1) == 40).all() or (decks[:, ~cards.basic] > pool_counts[:, ~cards.basic]).any():
        raise ValueError("builder made an illegal Limited deck")
    return decks.astype(np.int16)


def deck_ids(counts):
    return tuple(np.repeat(np.arange(len(counts)), counts).tolist())


def load_draft_weights(path, n, *, expected=None, judge=False, names=None):
    import hashlib

    import torch

    from .judge import DeckJudge
    from .models import CachedCards, DraftTransformer

    cls = DeckJudge if judge else DraftTransformer
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"checkpoint digest mismatch: {path}")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    model = cls(n)
    if not judge and "card.frozen_digest" in state:
        model.card = CachedCards.restore(state, model.card.embedding_dim, n, padded=True, names=names)
    if not judge and "history_is_prefix" in state:
        width = state["history.weight_hh_l0"].shape[1]
        model.configure_history("prefix" if state["history_is_prefix"] else "state", width)
    if not judge and "residual.weight" in state:
        model.configure_updates("residual")
    model.load_state_dict(state)
    model.eval()
    config = {"n_cards": n, "architecture": cls.__name__}
    if not judge:
        layer = model.encoder.layers[0]
        config.update(
            d=model.card.embedding_dim,
            layers=len(model.encoder.layers),
            heads=layer.self_attn.num_heads,
            dropout=layer.dropout.p,
            residual=model.residual is not None,
            history=model.history_mode,
        )
        if "card.frozen_digest" in state:
            config["encoder"] = bytes(model.card.frozen_digest.tolist()).hex()
    return model, {"file": path.name, "sha256": digest, "config": config}
