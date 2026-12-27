"""Benchmark released Premier drafters on the same frozen development tables."""

import argparse
import json
import subprocess
import sys
from functools import partial
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from bolt.cards import CardInfo
from bolt.data import ROOT
from bolt.play_arena import Catalog, fingerprint
from bolt.play_runner import MAX_MOVES, MAX_TURNS, run_games, run_parallel

# isort: split
from bolt.premier import (
    PILOT_V3,
    RELEASED,
    SERVICE,
    Cache,
    TreeMeter,
    atomic_json,
    build_pool_decks,
    confirmation_endpoint,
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

    # isort: split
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
    if a.development_pair:
        reference, arms = "control", ("control", "candidate")
        neighbor = "alternate_neighbors" if a.contested_neighbors else "human_model"
        models = {
            role: load_draft_weights(path, cards.n, names=cards.names)
            for role, path in zip(arms, a.development_pair, strict=True)
        }
        models[neighbor] = load_draft_weights(
            a.contested_neighbors or a.human, cards.n, names=cards.names,
            expected=None if a.contested_neighbors else RELEASED["human_model"],
        )  # fmt: skip
        if a.contested_neighbors and models[neighbor][1]["sha256"] == RELEASED["human_model"]:
            raise ValueError("alternate neighbors must differ from the released neighbors")
        models["judge_b"] = load_draft_weights(a.judge, cards.n, expected=RELEASED["judge_b"], judge=True)
        scope = "fixture-development-screen" if a.fixture else "development-screen"
    else:
        reference, neighbor, arms = SERVICE, "human_model", (SERVICE, "human_model", "bot_ppo_scratch")
        models = load_released(a, cards)
        scope = frozen.manifest["scope"]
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
            "seat0": [role for role in models if role in arms],
            "neighbors": neighbor,
            "builder_judge": "judge_b",
            "evaluation_baseline": reference,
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
            "scope": scope,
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
        for role in arms:
            arm_start = monotonic()
            records = draft_arm(
                frozen,
                tables,
                models[role][0],
                models[neighbor][0],
                models["judge_b"][0],
                cards,
                cat,
                [
                    frozen.manifest["arrays"]["val"]["sha256"],
                    frozen.manifest["registry"],
                    draft_protocol,
                    identities[role],
                    identities[neighbor],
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
        scoring = {role: score(legs, rows[reference], tables) for role, legs in rows.items()}
        if not a.development_pair:
            finalists = [role for role, result in scoring.items() if result["development_gain_supported"]]
            selected = reference
            if (
                not a.fixture
                and not a.low_cost
                and a.pilot == "smart-1x2"
                and finalists
                and not any(s["engine_errors"] for s in scoring.values())
            ):
                selected = max(finalists, key=lambda k: scoring[k]["gain_bounds"][0])
            report["development_incumbent"] = selected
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
                    if role != reference
                    for i, row in enumerate(arm)
                    if row["attempts"][-1]["result"] != rows[reference][i]["attempts"][-1]["result"]
                ),
                None,
            )
            if disagreement is not None:
                role, i = disagreement
                trace, _, _ = pilot_runner(
                    a.pilot, a.raw_pilot, workers=a.workers, max_moves=a.max_moves, max_turns=a.max_turns, trace=True
                )
                pair = [rows[name][i] for name in (reference, role)]
                original = [row["attempts"][-1] for row in pair]
                traces = trace([row["jobs"][len(row["attempts"]) - 1] for row in pair])
                replayed = all(
                    all(x[k] == y[k] for k in ("result", "moves", "turn"))
                    for x, y in zip(original, traces, strict=True)
                )
                atomic_json(
                    a.out / "replay.json",
                    {"roles": [reference, role], "matched": replayed, "legs": pair, "traces": traces},
                )
                report["disagreement_replay_matched"] = replayed
                if not replayed:
                    raise RuntimeError("Premier disagreement replay did not match the cached game")
    report["peak_tree_rss_mib"] = meter.stop()
    report.update(status="complete", scores=scoring)
    atomic_json(report_path, report)
    return report


def verify_readiness(spec, bundle, manifest):
    """Only development evidence may select the comparison or set the required sample size."""
    dev = spec["development"]
    if (
        dev["bundle"] != bundle
        or dev["manifest"] != manifest["id"]
        or dev["pilot"] != "smart-1x2"
        or dev["selected_before_confirmation"] is not True
    ):
        raise ValueError("development evidence does not identify this frozen comparison")
    panel = spec["panel"]
    exposure = panel["exposure"]
    if (
        exposure["test_array"] != manifest["arrays"]["test"]["sha256"]
        or not exposure["audit"].strip()
        or exposure["fresh_holdout"] is not True
        or exposure["excluded_test_ids"] != manifest["exposure"]["excluded_test_ids"]
        or manifest["exposure"]["confirmation_opened"]
    ):
        raise ValueError("confirmation requires an audited, previously unused holdout")
    sd = dev["group_sd_upper"]
    if dev["independent_groups"] < 30 or not isfinite(sd) or not 0 <= sd <= 2:
        raise ValueError("power requires variance evidence from at least 30 independent development groups")
    expected = max(30, ceil((2.8 * sd / 0.01) ** 2))
    if panel["groups"] < expected or panel["deals"] < 1 or panel["seed"] < 0:
        raise ValueError(f"confirmation requires at least {expected} independent groups and a fixed seeded panel")
    mode = spec["endpoint"]
    if mode == "stronger":
        lo = dev["gain_bounds"][0]
        lower = dev["bootstrap_95"][0]
        if not all(isfinite(v) for v in (lo, lower)) or lo < 0.01 or lower <= 0:
            raise ValueError("development did not select the stronger candidate")
        speed = None
    elif mode == "faster":
        data = dev["time_to_target"]
        if data["target_set_from_control_before_screening"] is not True or not 0 < data["target"] < 1:
            raise ValueError("screening must use a development target preset from the control")
        runs = data["matched_runs"]
        if len(runs) < 3 or len({r["seed"] for r in runs}) != len(runs):
            raise ValueError("speed needs at least three distinct matched training seeds")
        ratios = []
        for run in runs:
            old, new = run["incumbent_seconds"], run["candidate_seconds"]
            if old is None or new is None or not all(isfinite(v) and v > 0 for v in (old, new)):
                raise ValueError("both arms must reach the preset target on every matched seed")
            ratios.append(new / old)
        if max(ratios) > 0.75:
            raise ValueError("candidate did not reach the development target at least 25% sooner on every seed")
        speed = {"time_ratio_by_seed": dict(zip((str(r["seed"]) for r in runs), ratios, strict=True)),
                 "spread": [min(ratios), max(ratios)]}  # fmt: skip
    else:
        raise ValueError("endpoint must be stronger or faster")
    serving = spec["serving"]
    expected_surfaces = {"simulation", "practice", "redraft", "service"}
    cases = serving["history_replays"]
    if (
        serving["bundle"] != bundle
        or len(cases) < 2
        or not any(case["human_deviation"] and case["pack_has_duplicates"] for case in cases)
        or not serving["stateless_released_policy"] == RELEASED[SERVICE]
    ):
        raise ValueError("serving evidence is missing bound history or stateless replays")
    for case in cases:
        rankings = case["rankings"]
        legal = set(case["legal"])
        if (
            set(rankings) != expected_surfaces
            or not legal
            or any(set(order) != legal or len(order) != len(legal) for order in rankings.values())
            or any(order != rankings["simulation"] for order in rankings.values())
        ):
            raise ValueError("legal replay rankings differ across simulation, practice, redraft and service")
    budgets = serving["budgets"]
    measured = serving["measurements"]
    for metric in ("median_pick_ms", "p95_pick_ms", "peak_rss_mib"):
        baseline, candidate, ratio = measured["incumbent"][metric], measured["candidate"][metric], budgets[metric]
        if not all(isfinite(x) and x > 0 for x in (baseline, candidate, ratio)) or candidate > baseline * ratio:
            raise ValueError(f"candidate exceeded the predeclared serving budget for {metric}")
    return {"groups_required": expected, "speed": speed}


def deployment_paths(spec):
    paths = {}
    for arm in ("incumbent", "candidate"):
        settings = spec["bundles"][arm]
        paths[arm] = {
            key: Path(settings[key]).resolve() if settings.get(key) else None
            for key in ("drafter", "builder", "strength")
        }
        if paths[arm]["drafter"] is None or (paths[arm]["strength"] and not paths[arm]["builder"]):
            raise ValueError("each arm requires a drafter; a strength model requires a standalone builder")
    return paths


def bundle_identity(spec, paths, cards, catalog):
    identity = {}
    for arm, files in paths.items():
        settings = spec["bundles"][arm]
        ranker = files["strength"] is not None
        if ranker and (settings["builder_seed"] < 0 or settings["builder_steps"] < 1):
            raise ValueError("the ranked builder needs a positive proposal count and fixed seed")
        identity[arm] = {key: file_digest(file) if file else None for key, file in files.items()} | {
            "builder_seed": settings["builder_seed"] if ranker else None,
            "builder_steps": settings["builder_steps"] if ranker else None,
        }
    return identity | {"catalog": catalog.revision, "card_info": fingerprint(cards.info)}


def exclusive_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(content, f, allow_nan=False, indent=2)
        f.write("\n")


def confirmation_builders(spec, paths, cards, catalog, judge):
    import numpy as np

    # isort: split
    from train_premier import PairBuilder

    # isort: split
    from bolt import builder_checkpoint

    allowed = np.asarray([name in catalog.supported for name in cards.names])
    for arm, files in paths.items():
        if files["builder"] is None:
            yield arm, partial(greedy_confirmation_builder, judge=judge, cards=cards)
            continue
        model, _ = builder_checkpoint.load(files["builder"], "builder", cards, catalog)
        ranker = (
            builder_checkpoint.load(files["strength"], "strength", cards, catalog)[0] if files["strength"] else None
        )
        settings = spec["bundles"][arm]
        yield arm, PairBuilder(model, cards, judge, allowed, ranker, settings.get("builder_seed", 0),
                               settings.get("builder_steps", 0))  # fmt: skip


def greedy_confirmation_builder(pools, tables, *, judge, cards):
    return build_pool_decks(pools, judge, cards)


def confirmation_decks(frozen, tables, models, neighbors, builders, cards, catalog, path, batch):
    import numpy as np
    import torch

    # isort: split
    from bolt.sim import pools_to_counts

    allowed = np.asarray([name in catalog.supported for name in cards.names])
    result = {}
    for arm, model in models.items():
        parts = []
        for start in range(0, len(tables), batch):
            group = tables[start : start + batch]
            pools, log = draft_pools(frozen, "test", group, model, neighbors, greedy=True, compact=True)
            p = pools[:, 0]
            taken = log["action"].reshape(len(group), -1) + 1
            if not (p == taken).all() or not ((log["pack"] == taken.reshape(-1, 1)).any(-1)).all():
                raise ValueError("confirmation recorded an illegal pick")
            counts = pools_to_counts(p, cards.n)
            decks = builders[arm](pools, group)
            if (
                (decks < 0).any()
                or (decks[:, ~allowed] > 0).any()
                or (counts[:, ~allowed] > 0).any()
                or (decks.sum(1) != 40).any()
                or (decks[:, ~cards.basic] > counts[:, ~cards.basic]).any()
            ):
                raise ValueError("confirmation produced an illegal or unsupported pool or deck")
            parts.extend(
                {"pool": pool, "deck": deck} for pool, deck in zip(pools.tolist(), decks.tolist(), strict=True)
            )
        # Rebuild from saved pools with no drafter invocation.
        atomic_json(path / f"{arm}.json", parts)
        saved = json.loads((path / f"{arm}.json").read_text())
        for start in range(0, len(tables), batch):
            rows = saved[start : start + batch]
            rebuilt = builders[arm](torch.tensor([r["pool"] for r in rows]), tables[start : start + batch])
            if not np.array_equal(rebuilt, [r["deck"] for r in rows]):
                raise ValueError("standalone builder failed saved-pool parity")
        result[arm] = [deck_ids(row["deck"]) for row in saved]
    return result


def replay_serving(cards, packs, model, released, neighbor, seeds):
    """Exercise real HTTP requests and compare the policy's distinct-card orders on identical histories."""
    import numpy as np
    import torch
    from fastapi.testclient import TestClient

    # isort: split
    from bolt.practice import PracticeDraft

    # isort: split
    from bolt.rl import draft_sequence
    from bolt.service import Kit, create_app

    kit = Kit(cards, released, neighbor, None, packs, None, history_coach=model)
    captured, timings, cases = [], [], []
    key = {"X-Bolt-Key": "premier-local-serving-check"}

    def track(_module, _inputs, logits):
        captured.append(logits[0].detach())

    def order(logits, legal):
        return sorted(legal, key=lambda c: (-float(logits[c]), c))

    hook = model.register_forward_hook(track)
    try:
        with TestClient(create_app(kit, key=key["X-Bolt-Key"])) as session:
            stateless = [cards.names[int(c) - 1] for c in packs[0] if c]
            request = {"set": "FDN", "pack": stateless, "pack_number": 1, "pick_number": 1}
            reply = session.post("/v1/draft/pick", headers=key, json=request)
            reply.raise_for_status()
            if captured or set(stateless) != {row["name"] for row in reply.json()["ranked"]}:
                raise ValueError("stateless requests changed their policy or legal-card ranking")
            for seed in seeds:
                practice = PracticeDraft(packs, neighbor, model, cards.n, seed)
                # The action schedule does not depend on the model being timed.
                while not practice.done:
                    pack = practice.human_pack()
                    take = min(pack) if seed % 2 == 0 else max(pack)
                    practice.pick(pack.index(take))
                practice_scores = captured.copy()
                captured.clear()
                taken = [row["took"] for row in practice.log]
                redraft = practice.redraft_with_coach(taken)
                if any(row["pack"] != ref["pack"] for row, ref in zip(redraft.log, practice.log, strict=True)):
                    raise ValueError("redraft did not recreate the observed history")
                redraft_scores = captured.copy()
                captured.clear()
                reply = session.post("/v1/draft", headers=key, json={"set": "FDN", "seed": seed, "bots": "human"})
                reply.raise_for_status()
                state = reply.json()["state"]
                for actual, step in zip(taken, practice.log, strict=True):
                    if [card["card_id"] for card in state["pack"]] != step["pack"]:
                        raise ValueError("service and practice did not observe the same offers")
                    start = perf_counter()
                    reply = session.post(
                        f"/v1/draft/{state['draft_id']}/pick", headers=key,
                        json={"version": state["version"], "card_id": actual},
                    )  # fmt: skip
                    timings.append((perf_counter() - start) * 1000)
                    reply.raise_for_status()
                    state = reply.json()
                if [c["card_id"] for c in state["pool"]] != taken or not state["done"]:
                    raise ValueError("service did not replay the selected actions")
                service_scores = captured.copy()
                offers = [
                    [c + 1 for c in step["pack"]] + [0] * (packs.shape[1] - len(step["pack"])) for step in practice.log
                ]
                with torch.no_grad():
                    scores, _, _ = draft_sequence(model, torch.tensor([offers]), torch.tensor([taken]))
                deviated = False
                for position, (sim, prac, red, svc, step) in enumerate(
                    zip(scores[0], practice_scores, redraft_scores, service_scores, practice.log, strict=True)
                ):
                    legal = sorted(set(step["pack"]))
                    rankings = {
                        name: order(logits, legal)
                        for name, logits in (
                            ("simulation", sim),
                            ("practice", prac),
                            ("redraft", red),
                            ("service", svc),
                        )
                    }
                    if any(rank != rankings["simulation"] for rank in rankings.values()):
                        raise ValueError(f"serving replay disagrees at seed {seed}, pick {position + 1}")
                    cases.append(
                        {
                            "seed": seed,
                            "position": position,
                            "legal": legal,
                            "human_deviation": deviated,
                            "pack_has_duplicates": len(legal) < len(step["pack"]),
                            "rankings": rankings,
                        }
                    )
                    deviated |= step["took"] != rankings["simulation"][0]
                captured.clear()
    finally:
        hook.remove()
    if not any(case["human_deviation"] and case["pack_has_duplicates"] for case in cases):
        raise ValueError("use development seeds with duplicate offers after a human deviation")
    return {"median_pick_ms": float(np.median(timings)), "p95_pick_ms": float(np.percentile(timings, 95))}, cases


def serving_sources():
    return {
        name: file_digest(ROOT / "src/bolt" / f"{name}.py")
        for name in ("practice", "service", "deck_builder", "builder_eval", "builder_checkpoint", "rl", "sim", "models")
    }


def measure_serving(a):
    settings = json.loads(a.confirmation_spec.read_text())
    if a.out.exists():
        raise ValueError("serving evidence requires a new output file")
    paths = deployment_paths(settings)
    if a.measure_serving_arm:
        import resource

        runtime(a.threads)
        cards, cat = CardInfo(), Catalog.engine()
        frozen = read_frozen(a.manifest, cat, benchmark=True)
        if frozen.manifest["cards"] != cards.names:
            raise ValueError("serving measurement catalog differs from the checkpoint catalog")
        bundles = bundle_identity(settings, paths, cards, cat)
        arm = a.measure_serving_arm
        policy, _ = load_draft_weights(
            paths[arm]["drafter"], cards.n, expected=bundles[arm]["drafter"], names=cards.names
        )
        # Separate instances ensure a stateless request cannot masquerade as a candidate call.
        released, _ = load_draft_weights(a.service, cards.n, expected=RELEASED[SERVICE])
        neighbor, _ = load_draft_weights(a.human, cards.n, expected=RELEASED["human_model"])
        measured, cases = replay_serving(cards, frozen.packs("val"), policy, released, neighbor, a.serving_seeds)
        measured["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        atomic_json(
            a.out, {"manifest": frozen.manifest["id"], "bundle": bundles, "measurements": measured, "cases": cases}
        )
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out.parent, prefix=".serving-") as folder:
        reports = {}
        for arm in ("incumbent", "candidate"):
            target = Path(folder) / f"{arm}.json"
            subprocess.run(
                [sys.executable, __file__, "--measure-serving-arm", arm, "--manifest", str(a.manifest), "--out",
                 str(target), "--confirmation-spec", str(a.confirmation_spec), "--human", str(a.human),
                 "--service", str(a.service), "--threads", str(a.threads), "--serving-seeds", *map(str, a.serving_seeds)],
                check=True,
            )  # fmt: skip
            reports[arm] = json.loads(target.read_text())
        incumbent, candidate = reports["incumbent"], reports["candidate"]
        if any(incumbent[k] != candidate[k] for k in ("bundle", "manifest")):
            raise ValueError("serving arms did not measure the same frozen inputs")
        atomic_json(
            a.out,
            {
                "manifest": candidate["manifest"],
                "bundle": candidate["bundle"],
                "threads": a.threads,
                "seeds": a.serving_seeds,
                "sources": serving_sources(),
                "runner": file_digest(__file__),
                "stateless_released_policy": RELEASED[SERVICE],
                "budgets": settings["serving"]["budgets"],
                "measurements": {arm: report["measurements"] for arm, report in reports.items()},
                "history_replays": candidate["cases"],
                "incumbent_history_replays": incumbent["cases"],
                "scope": "development draft-session HTTP in separate processes; player not loaded",
            },
        )


def confirm(a):
    runtime(a.threads)
    cards, cat = CardInfo(), Catalog.engine()
    frozen = read_frozen(a.manifest, cat, benchmark=True)
    if frozen.manifest["cards"] != cards.names:
        raise ValueError("confirmation catalog differs from the builder input catalog")
    spec = json.loads(a.confirmation_spec.read_text())
    paths = deployment_paths(spec)
    bundles = bundle_identity(spec, paths, cards, cat)
    serving = json.loads(a.serving_evidence.read_text())
    if (
        serving["manifest"] != frozen.manifest["id"]
        or serving["budgets"] != spec["serving"]["budgets"]
        or serving["sources"] != serving_sources()
        or serving["runner"] != file_digest(__file__)
        or serving["threads"] != a.threads
    ):
        raise ValueError("serving evidence must match the frozen development, budgets and runtime")
    ready = verify_readiness(spec | {"serving": serving}, bundles, frozen.manifest)
    original = file_digest(a.human)
    contested = file_digest(a.contested_neighbors)
    judge_id = file_digest(a.judge)
    if original != RELEASED["human_model"] or judge_id != RELEASED["judge_b"] or contested == original:
        raise ValueError("use the released original neighbors and judge, and a distinct contested neighbor checkpoint")
    runners = {
        name: pilot_runner(name, a.raw_pilot, workers=a.workers, max_moves=a.max_moves, max_turns=a.max_turns)
        for name in ("smart-1x2", "raw")
    }
    identity = {
        "schema": "premier-confirm-v1", "manifest": frozen.manifest["id"], "spec": file_digest(a.confirmation_spec),
        "endpoint": spec["endpoint"], "primary_pilot": "raw", "acceptable_loss": 0.01,
        "panel": spec["panel"], "bundles": bundles, "neighbors": {"original": original, "contested": contested},
        "judge": judge_id, "pilots": {k: v[1] for k, v in runners.items()}, "draft": draft_identity(),
        "confirmation_runner": file_digest(__file__),
        "serving_evidence": file_digest(a.serving_evidence),
        "execution": {"draft_batch": a.draft_batch, "game_batch": a.game_batch, "game_workers": a.workers},
    }  # fmt: skip
    identity = json.loads(json.dumps(identity, allow_nan=False))
    seal = fingerprint(identity)
    record = {"seal": seal, "identity": identity, "readiness": ready}
    if a.seal_confirmation:
        exclusive_json(a.seal_confirmation, record)
        return record
    if json.loads(a.run_confirmation.read_text()) != record:
        raise ValueError("confirmation inputs no longer match the frozen comparison")
    report_path = a.out / "report.json"
    if report_path.exists():
        prior = json.loads(report_path.read_text())
        if prior["seal"] != seal:
            raise ValueError("output belongs to another confirmation")
        if prior["status"] == "complete":
            return prior
    models = {arm: load_draft_weights(files["drafter"], cards.n, expected=bundles[arm]["drafter"],
                                    names=cards.names)[0] for arm, files in paths.items()}  # fmt: skip
    judge, _ = load_draft_weights(a.judge, cards.n, expected=judge_id, judge=True)
    builders = dict(confirmation_builders(spec, paths, cards, cat, judge))
    neighbors = {
        "original": load_draft_weights(a.human, cards.n, expected=original)[0],
        "contested": load_draft_weights(a.contested_neighbors, cards.n, expected=contested, names=cards.names)[0],
    }
    panel = spec["panel"]
    tables = frozen.confirmation_panel(seal, panel["groups"], panel["deals"], panel["seed"], output=a.out)
    field = frozen.field("test")
    atomic_json(a.out / "tables.json", tables)
    rollback = {key: str(file) if file else None for key, file in paths["incumbent"].items()}
    report = record | {"status": "running", "rollback_inputs": rollback, "serving": serving}
    atomic_json(report_path, report)
    played = {}
    with Cache(a.out / "games.sqlite3") as cache:
        for name, neighbor, pilot in (
            ("primary", "original", "raw"), ("smart", "original", "smart-1x2"),
            ("contested", "contested", "raw"),
        ):  # fmt: skip
            if neighbor == "contested" or name == "primary":
                decks = confirmation_decks(frozen, tables, models, neighbors[neighbor], builders, cards, cat,
                                           a.out / "decks" / neighbor, a.draft_batch)  # fmt: skip
            run, protocol, _ = runners[pilot]
            rows = {}
            for arm, lists in decks.items():
                jobs = [
                    leg for table, deck in zip(tables, lists, strict=True) for leg in paired_legs(table, deck, field)
                ]
                rows[arm] = play_legs(jobs, run, identity=protocol, cache=cache, batch=a.game_batch)
            atomic_json(a.out / f"{name}.json", rows)
            played[name] = rows
    results = {name: score(rows["candidate"], rows["incumbent"], tables) for name, rows in played.items()}
    primary = played["primary"]
    effects = results["primary"]["table_effects"]
    worst = sorted(tables, key=lambda t: (effects[t["id"]][0], t["id"]))[: ceil(len(tables) / 10)]
    selected = {row["id"] for row in worst}
    results["worst_decile"] = score(
        *([leg for leg in primary[arm] if leg["table"] in selected] for arm in ("candidate", "incumbent")), worst
    )
    decision = confirmation_endpoint(results, spec["endpoint"], panel["groups"])
    report.update(status="complete", scores=results, **decision)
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
    comparison = ap.add_mutually_exclusive_group()
    comparison.add_argument(
        "--seal-confirmation", type=Path, help="freeze a development-selected protocol to a new file"
    )
    comparison.add_argument("--run-confirmation", type=Path, help="run only the previously sealed confirmation")
    comparison.add_argument("--measure-serving", action="store_true", help="capture matched development HTTP evidence")
    comparison.add_argument("--measure-serving-arm", choices=("incumbent", "candidate"), help=argparse.SUPPRESS)
    comparison.add_argument(
        "--development-pair", type=Path, nargs=2, metavar=("CONTROL", "CANDIDATE"),
        help="compare two frozen drafter checkpoints on development only, with the greedy builder",
    )  # fmt: skip
    ap.add_argument("--serving-seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--confirmation-spec", type=Path, help="frozen bundle, panel, readiness and serving budgets JSON")
    ap.add_argument(
        "--serving-evidence", type=Path, help="development replay and measurement report from --measure-serving"
    )
    ap.add_argument(
        "--contested-neighbors", type=Path, help="alternate neighbors for a development pair or confirmation"
    )
    add_weights(ap)
    add_pilot(ap)
    a = ap.parse_args()
    if a.pilot == "rules" and not (a.fixture or a.low_cost):
        ap.error("rules pilot requires --fixture or --low-cost")
    if min(a.threads, a.max_moves, a.max_turns, a.draft_batch, a.game_batch) < 1:
        ap.error("use positive limits and batch sizes")
    a.workers = game_workers(ap, a)
    if a.measure_serving or a.measure_serving_arm:
        if (
            a.fixture or not a.confirmation_spec or min(a.serving_seeds) < 0
            or not 2 <= len(set(a.serving_seeds)) == len(a.serving_seeds)
        ):  # fmt: skip
            ap.error("serving measurements require production inputs and two or more distinct development seeds")
        measure_serving(a)
        return
    if a.seal_confirmation or a.run_confirmation:
        if a.fixture or a.low_cost or not a.confirmation_spec or not a.contested_neighbors or not a.serving_evidence:
            ap.error(
                "confirmation requires production pilots, a readiness spec, contested neighbors and serving evidence"
            )
        result = confirm(a)
        print(json.dumps({"seal": result["seal"], "decision": result.get("decision", "not_opened")}))
        return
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
    if not a.development_pair:
        print(f"Development incumbent: {report['development_incumbent']}")


if __name__ == "__main__":
    main()
