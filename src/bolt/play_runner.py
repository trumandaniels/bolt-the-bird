"""Plays many games at once with the play network (Phase 4, P3b; docs/play/P3_DESIGN.md).

`run_games` keeps a batch of games in lockstep. Seats are "net" (the network chooses), "rules" (the
rules-based player) or "smart" (the smart player, via Game.smart with the seed the engine's own smart
games use, so its games match the engine's exactly). Whenever games wait on the network, all their
decisions go through one forward pass. Moves with one legal option are played without asking.

Recorded steps (the network's seats by default, or the seats in `record`, e.g. the smart player as a
teacher for distillation) carry the encoding, the chosen move, and, for network moves, its log
probability and the value estimate. `run_parallel` splits the jobs across worker processes; a worker
that dies (the engine's rare memory corruption) has its share rerun in a fresh process.
"""

import contextlib
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from time import monotonic, process_time

MAX_TURNS = 200  # the engine's own limit (bolt-cards play.rs)
# A player can loop inside one turn (activating an ability forever), where the turn limit never
# triggers; normal games take a few hundred moves. Capped games count as timeouts.
MAX_MOVES = 20_000


def _result(g) -> str:
    return g.result()


def _forward(net, encs, chunk=256):
    import torch

    from bolt.play_encoding import collate

    logits, values = [], []
    with torch.no_grad():
        for i in range(0, len(encs), chunk):
            lg, v = net(collate(encs[i : i + chunk]))
            logits += list(lg)
            values += v.tolist()
    return logits, values


def run_games(net, jobs, seats=("net", "rules"), sample=True, seed=0, smart=(1, 2), record=None,
              max_turns=MAX_TURNS, game_offset=0, max_moves=MAX_MOVES, label_with=None, opp_net=None,
              trace=False, distinct_caps=False):  # fmt: skip
    """Play ordered jobs (deck_a, deck_b, seed, first[, shuffle_seeds]).

    Trace records the played action indices and tactical moves. Premier sets distinct_caps to
    distinguish a move or turn cap from a genuine draw; other callers keep the timeout result.

    label_with=(rollouts, candidates): recorded network steps get the smart player's choice in that
    position as "action" (the label) and the network's own move as "played", which is what the game
    follows (DAgger: the teacher labels the positions the student reaches)."""
    import bolt_engine as be

    record = {i for i, s in enumerate(seats) if s == "net"} if record is None else set(record)
    if record or any(seat in ("net", "opp") for seat in seats):
        import torch

        from bolt.play_encoding import encode

        gen = torch.Generator().manual_seed(seed) if sample else None

    games = []
    results = [None] * len(jobs)
    moves = [0] * len(jobs)
    traces = [[] for _ in jobs] if trace else None
    key_moves = [[] for _ in jobs] if trace else None
    steps, live = [], []

    def engine_error(exc):
        if not isinstance(exc, Exception) and type(exc).__module__ != "pyo3_runtime":
            raise exc
        return f"{type(exc).__name__}: {exc}"

    def finish(gi, result, error=None):
        g = games[gi]
        row = {"result": result, "turn": g.turn if g is not None else None, "moves": moves[gi]}
        if error is not None:
            row["error"] = error
        if trace:
            row.update(actions=traces[gi], key_moves=key_moves[gi])
        results[gi] = row

    for gi, job in enumerate(jobs):
        try:
            games.append(be.Game(*job) if len(job) == 4 else be.Game.crossed(*job))
        except BaseException as exc:
            games.append(None)
            finish(gi, "error", engine_error(exc))
        else:
            live.append(gi)

    def play(gi, i):
        g = games[gi]
        if trace:
            pending = g.pending()
            if pending in ("ChooseTarget", "DeclareAttackers", "DeclareBlockers", "Decide", "Divide"):
                key_moves[gi].append([moves[gi], g.turn, g.to_act(), pending, list(g.legal_actions()[i])])
            traces[gi].append(i)
        g.step(i)
        moves[gi] += 1

    while live:
        waiting = []
        for gi in live:
            g = games[gi]
            try:
                while True:
                    if g.is_over():
                        finish(gi, _result(g))
                        break
                    if g.turn > max_turns:
                        finish(gi, "turn_cap" if distinct_caps else "timeout")
                        break
                    if moves[gi] >= max_moves:
                        finish(gi, "move_cap" if distinct_caps else "timeout")
                        break
                    who = g.to_act()
                    seat = seats[who]
                    if seat in ("net", "opp"):
                        obs = g.observation(who)
                        if len(obs["legal_actions"]) == 1:
                            play(gi, 0)
                            continue
                        waiting.append((gi, who, encode(obs, who)))
                        break
                    if seat == "rules":
                        i = g.baseline()
                    else:
                        search = (1, 2) if seat == "smart-1x2" else smart
                        i = g.smart(*search, (jobs[gi][2] * 1_000_003 + moves[gi]) % 2**64)
                    if who in record:
                        obs = g.observation(who)
                        if len(obs["legal_actions"]) > 1:
                            steps.append({"game": game_offset + gi, "seat": who, "enc": encode(obs, who),
                                          "action": i, "logp": None, "value": None})  # fmt: skip
                    play(gi, i)
            except BaseException as exc:
                finish(gi, "error", engine_error(exc))
        if waiting:
            mine = [w for w in waiting if seats[w[1]] == "net"]
            theirs = [w for w in waiting if seats[w[1]] == "opp"]
            logits, values = _forward(net, [e for _, _, e in mine]) if mine else ([], [])
            if theirs:
                lo, vo = _forward(opp_net, [e for _, _, e in theirs])
                logits, values = logits + lo, values + vo
            for (gi, who, enc), lg, v in zip(mine + theirs, logits, values, strict=True):
                lp = torch.log_softmax(lg[: len(enc["act_kind"])], 0)
                i = int(torch.multinomial(lp.exp(), 1, generator=gen)) if sample else int(lp.argmax())
                if who in record and seats[who] == "net":
                    step = {"game": game_offset + gi, "seat": who, "enc": enc, "action": i, "logp": float(lp[i]),
                            "value": v}  # fmt: skip
                    if label_with is not None:
                        seed_ = (jobs[gi][2] * 1_000_003 + moves[gi]) % 2**64
                        step["played"] = i
                        try:
                            step["action"] = games[gi].smart(label_with[0], label_with[1], seed_)
                        except Exception:
                            step = None
                    if step is not None:
                        steps.append(step)
                try:
                    play(gi, i)
                except BaseException as exc:
                    finish(gi, "error", engine_error(exc))
        live = [gi for gi in live if results[gi] is None]
    return {"results": results, "steps": steps}


def _die_with_parent(parent: int) -> None:
    """Pool initializer: a worker whose parent is gone exits instead of playing on (2026-11-18:
    workers of killed evaluations looped for two hours at full CPU)."""
    import threading
    import time

    if sys.platform == "linux":
        import ctypes
        import signal

        # The watchdog thread cannot run during a native engine call holding the GIL.
        pr_set_pdeathsig = 1
        prctl = ctypes.CDLL(None).prctl
        installed = prctl(pr_set_pdeathsig, ctypes.c_ulong(signal.SIGKILL), *[ctypes.c_ulong(0)] * 3) == 0
        if os.getppid() != parent:
            os._exit(1)
        if installed:
            return

    def watch():
        while True:
            time.sleep(1)
            if os.getppid() != parent:
                os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _load(net_state):
    if net_state is None:
        return None
    from bolt.play_net import PlayNet

    config, state = net_state
    net = PlayNet(**config)
    net.load_state_dict(state)
    return net.eval()


def _state(net):
    return None if net is None else (net.config, {k: v.cpu() for k, v in net.state_dict().items()})


def _worker(args):
    net_state, jobs, kw = args
    compact = kw.pop("compact", False)
    if net_state is not None or kw.get("opp_net") is not None or kw.get("record") or compact:
        import torch

        torch.set_num_threads(1)
    net = _load(net_state)
    if "opp_net" in kw:
        kw["opp_net"] = _load(kw["opp_net"])
    out = run_games(net, jobs, **kw)
    if compact:  # arrays, not Python dicts: ~30x smaller to send back and to hold
        from bolt.play_data import to_arrays

        off = kw.get("game_offset", 0)
        for st in out["steps"]:
            st["game"] -= off
        arr = to_arrays(out["steps"], out["results"])
        arr["game"] += off
        out = {"results": out["results"], "arrays": arr}
    return out


def _timed_worker(args):
    start, cpu = monotonic(), process_time()
    out = _worker(args)
    return out, (os.getpid(), start, monotonic(), process_time() - cpu)


def run_parallel(net, jobs, workers=6, chunk=None, seed=0, retries=2, compact=False, isolate=False, timings=None, **kw):
    """Run jobs in spawn workers and return results in input order.

    With compact=True, return play-data arrays instead of steps. With isolate=True, retry split
    chunks after repeated crashes and report only the failed jobs. When provided, timings
    receives one record per pool lifetime.
    """
    net_state = _state(net)
    if kw.get("opp_net") is not None:
        kw["opp_net"] = _state(kw["opp_net"])
    chunk = chunk or max(1, -(-len(jobs) // workers))
    parts = {k: jobs[k : k + chunk] for k in range(0, len(jobs), chunk)}
    done: dict = {}

    def collect(pending, count):
        started = monotonic() if timings is not None else None
        workers_used = {} if timings is not None else None
        worker = _worker if timings is None else _timed_worker
        with ProcessPoolExecutor(count, mp_context=mp.get_context("spawn"), initializer=_die_with_parent,
                                 initargs=(os.getpid(),)) as ex:  # fmt: skip
            futs = {}
            with contextlib.suppress(BrokenProcessPool):
                for k, part in pending.items():
                    opts = {**kw, "seed": seed + k, "game_offset": k, "compact": compact}
                    futs[ex.submit(worker, (net_state, part, opts))] = k
            for f in as_completed(futs):
                with contextlib.suppress(BrokenProcessPool):
                    result = f.result()
                    if timings is not None:
                        result, (pid, first, last, cpu) = result
                        row = workers_used.setdefault(
                            pid, {"first": first, "last": last, "busy_seconds": 0.0, "cpu_seconds": 0.0, "tasks": 0}
                        )
                        row["first"] = min(row["first"], first)
                        row["last"] = max(row["last"], last)
                        row["busy_seconds"] += last - first
                        row["cpu_seconds"] += cpu
                        row["tasks"] += 1
                    done[futs[f]] = result
        if timings is not None:
            ended = monotonic()
            finishes = [row["last"] for row in workers_used.values()]
            timings.append(
                {
                    "wall_seconds": ended - started,
                    "startup_seconds": min(row["first"] for row in workers_used.values()) - started
                    if finishes
                    else None,
                    "finish_gap_seconds": max(finishes) - min(finishes) if finishes else None,
                    "shutdown_seconds": ended - max(finishes) if finishes else None,
                    "jobs": sum(map(len, pending.values())),
                    "submitted_tasks": len(futs),
                    "workers": {
                        pid: {**row, "first": row["first"] - started, "last": row["last"] - started}
                        for pid, row in workers_used.items()
                    },
                }
            )

    pending = parts
    for _ in range(retries + 1):
        if not pending:
            break
        collect(pending, workers)
        pending = {k: part for k, part in pending.items() if k not in done}
    if pending and not isolate:
        raise RuntimeError(f"worker processes kept dying on job chunks {list(pending)}")

    def isolate_failure(k, part):
        collect({k: part}, 1)
        if k in done:
            return
        if len(part) > 1:
            mid = len(part) // 2
            isolate_failure(k, part[:mid])
            isolate_failure(k + mid, part[mid:])
            return
        result = {"result": "error", "turn": None, "moves": None, "error": "worker process died"}
        done[k] = {"results": [result], "steps": []}

    for k, part in pending.items():
        isolate_failure(k, part)
    keys = sorted(done)
    results = [r for k in keys for r in done[k]["results"]]
    if compact:
        from bolt.play_data import concat, to_arrays

        arrays = [done[k]["arrays"] for k in keys if "arrays" in done[k]]
        return {"results": results, "arrays": concat(arrays) if arrays else to_arrays([], results)}
    return {"results": results, "steps": [st for k in keys for st in done[k]["steps"]]}
