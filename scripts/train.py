"""Train a draft model on human picks; report test accuracy in the same format as the baselines.

python scripts/train.py --model mlp
python scripts/train.py --model transformer --epochs 3
"""

import argparse
import json
import resource
import sys
import time
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

# isort: split
from bolt.data import DATA, load_cards, load_picks, subset
from bolt.evaluate import report
from bolt.premier import atomic_json

# isort: split
from bolt.models import MODELS, OraclePoolMLP, PoolMLP, oracle_features
from bolt.premier_data import draft_histories, file_digest

FIELDS = ["pool", "pack", "pack_number", "pick_number", "pick"]


def tensors(d: dict) -> dict:
    out = {k: torch.from_numpy(d[k].astype(np.int64) if k == "pick" else d[k]) for k in FIELDS}
    out["pool"] = out["pool"][:, :42]  # pool before a pick never exceeds 41
    return out


def batches(t: dict, bs: int, device, shuffle: bool, rng=None):
    n = len(t["pick"])
    order = torch.from_numpy(rng.permutation(n)) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        idx = order[i : i + bs]
        yield {k: v[idx].to(device) for k, v in t.items()}


@torch.no_grad()
def predict(model, t: dict, device, bs=4096) -> np.ndarray:
    model.eval()
    out = []
    for b in batches(t, bs, device, False):
        out.append(model(b["pool"], b["pack"], b["pack_number"], b["pick_number"]).argmax(1).cpu())
    model.train()
    return torch.cat(out).numpy()


def run_draft_epoch(model, auxiliary, task, episodes, opt, labels, deadline):
    from bolt import rl, sim

    positions = sim.PACK * sim.ROUNDS
    metrics = torch.zeros((positions, 3), dtype=torch.float64)
    calibration = torch.zeros((10, 3), dtype=torch.float64)
    aux_sum = aux_count = 0.0
    drafts = 0
    for ids, packs, choices in episodes:
        if time.monotonic() >= deadline:
            return None
        offers = torch.as_tensor(packs, dtype=torch.long)
        picks = torch.as_tensor(choices, dtype=torch.long)
        logits, pools, memory = rl.draft_sequence(model, offers, picks)
        eligible = ~sim.forced_picks(offers)[0]
        selected = logits.log_softmax(-1).gather(-1, picks[..., None]).squeeze(-1)
        loss = -(selected * eligible).sum() / eligible.sum().clamp_min(1)
        if auxiliary is not None:
            search = model.card(offers).sum(-2) / sim.PACK
            label_options = {}
            if task == "wheel":
                # The action is revealed only to this conditional target, not to draft_sequence.
                action = model.card(picks + 1)
            else:
                action = model.card(pools).sum(-2) / positions
                if task == "maindeck":
                    actual = [labels.get(key) for key in ids]
                    zero = np.zeros(model.n_cards, dtype=np.uint8)
                    label_options = {
                        "pools": pools,
                        "decks": torch.as_tensor(np.stack([zero if row is None else row for row in actual])),
                        "labeled": torch.tensor([row is not None for row in actual]),
                    }
            context = memory.reshape(*picks.shape, -1)
            estimate = auxiliary(torch.cat((search, action, context), dim=-1))
            targets, copies = rl.history_targets(task, offers, picks, model.n_cards, **label_options)
            if task == "future":
                terms = copies * F.poisson_nll_loss(estimate, targets, reduction="none")
            else:
                terms = copies * F.softplus(estimate) - targets * estimate
            total, denom = terms.sum(), copies.sum()
            loss = loss + total / denom.clamp_min(1)
            aux_sum += total.detach().item()
            aux_count += denom.item()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite Premier imitation loss")
        if opt is not None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            confidence, chosen = logits.detach().softmax(-1).max(-1)
            hits = chosen == picks
            metrics[:, 0] += eligible.sum(0)
            metrics[:, 1] += (hits & eligible).sum(0)
            metrics[:, 2] -= (selected.detach() * eligible).sum(0)
            bins = (confidence[eligible] * len(calibration)).long().clamp_max(len(calibration) - 1)
            weights = torch.stack(
                (torch.ones_like(confidence[eligible]), confidence[eligible], hits[eligible]), 1
            ).double()
            calibration.index_add_(0, bins, weights)
        drafts += len(picks)
    count, hits, nll = metrics.sum(0).tolist()
    if not drafts or not count:
        raise ValueError("need complete draft histories with non-forced decisions")
    return {
        "drafts": drafts,
        "choices": int(count),
        "accuracy": hits / count,
        "log_loss": nll / count,
        "log_loss_by_pick": [nll / n if n else None for n, _, nll in metrics.tolist()],
        "calibration_error": float((calibration[:, 1] - calibration[:, 2]).abs().sum() / count),
        "aux_loss": aux_sum / aux_count if aux_count else None,
        "aux_exposures": int(aux_count),
    }


def premier_imitation(a):
    from bolt import builder_data, cards, models, play_arena, premier, premier_data

    start = time.monotonic()
    deadline = start + a.budget_seconds
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    torch.backends.mha.set_fastpath_enabled(False)
    rng = np.random.default_rng(a.seed)
    catalog = play_arena.Catalog.engine()
    frozen = premier_data.read_frozen(a.premier, catalog, benchmark=not a.fixture)
    names = frozen.manifest["cards"]
    if a.init:
        model, initial = premier.load_draft_weights(Path(a.init), len(names), names=names)
        if model.history_mode and a.history_mode != model.history_mode:
            raise ValueError("initial draft checkpoint uses a different history mode")
    else:
        model, initial = MODELS["transformer"](len(names)), None
    if not model.history_mode:
        model.configure_history(a.history_mode)
    encoder = None
    if a.card_encoder:
        artifact = torch.load(a.card_encoder, map_location="cpu", weights_only=True)
        models.use_card_vectors(model, artifact, names, padded=True)
        encoder = {"digest": artifact["digest"], "provenance": artifact["provenance"]}
    auxiliary = None
    labels = {"train": {}, "val": {}}
    builder_id = None
    if a.auxiliary == "maindeck":
        data = builder_data.read_builder(a.builder_data, cards.CardInfo(), catalog)
        if data.manifest["premier"] != frozen.manifest["id"]:
            raise ValueError("deck labels must come from the same Premier histories")
        builder_id = data.manifest["id"]
        for split in labels:
            for ids, _, decks in data.batches(split, 256, with_ids=True):
                labels[split].update(zip(ids.tolist(), decks, strict=True))
    parameters = list(model.parameters())
    if a.auxiliary != "none":
        auxiliary = torch.nn.Linear(2 * model.card.embedding_dim + model.history.hidden_size, len(names))
        parameters.extend(auxiliary.parameters())
    opt = torch.optim.AdamW(parameters, lr=a.lr)
    out = a.out
    checkpoint = a.checkpoint
    if out.exists() or checkpoint.exists():
        raise ValueError("use a new imitation output and checkpoint")
    identity = {
        "manifest": frozen.manifest["id"],
        "scope": frozen.manifest["scope"],
        "initial": initial,
        "history_mode": a.history_mode,
        "auxiliary": a.auxiliary,
        "builder_labels": builder_id,
        "encoder": encoder,
        "seed": a.seed,
        "threads": a.threads,
        "parameters": sum(p.numel() for p in model.parameters()),
        "budget_seconds": a.budget_seconds,
        "draft_batch": a.draft_batch,
        "train_limit": a.draft_limit,
        "val_limit": a.dev_limit,
    }
    history = []
    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        model.train()
        train = run_draft_epoch(
            model,
            auxiliary,
            a.auxiliary,
            frozen.histories("train", a.draft_batch, rng=rng, limit=a.draft_limit),
            opt,
            labels["train"],
            deadline,
        )
        if train is None:
            break
        model.eval()
        with torch.no_grad():
            val = run_draft_epoch(
                model,
                auxiliary,
                a.auxiliary,
                frozen.histories("val", a.draft_batch, limit=a.dev_limit),
                None,
                labels["val"],
                deadline,
            )
        if val is None:
            break
        if val["log_loss"] < best:
            best = val["log_loss"]
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temp = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(checkpoint)
        history.append({"epoch": epoch, "train": train, "val": val, "elapsed_seconds": time.monotonic() - start})
        premier.atomic_json(out, {"identity": identity, "epochs": history, "status": "running"})
    status = "complete" if len(history) == a.epochs else "budget_reached"
    premier.atomic_json(
        out,
        {"identity": identity, "epochs": history, "status": status, "elapsed_seconds": time.monotonic() - start},
    )
    return history


def premier_encoder(a):
    from bolt import builder_data, cards, data, models, play_arena, premier, premier_data, sim

    start = time.monotonic()
    torch.set_num_threads(a.threads)
    catalog = play_arena.Catalog.engine()
    info = cards.CardInfo()
    frozen = premier_data.read_frozen(a.premier, catalog, benchmark=not a.fixture)
    builds = builder_data.read_builder(a.builder_data, info, catalog)
    if builds.manifest["premier"] != frozen.manifest["id"] or info.names != frozen.manifest["cards"]:
        raise ValueError("encoder needs draft and builder labels from the same Premier histories")
    oracle = a.oracle or data.ASSETS / "FDN_oracle.json"
    printed = cards.printed_features(info, json.loads(oracle.read_text()))
    labels = np.zeros((2, 2, info.n), dtype=np.int64)
    for _, offers, picks in frozen.histories("train", a.draft_batch, limit=a.draft_limit):
        if time.monotonic() - start > a.budget_seconds:
            raise TimeoutError("encoder budget ended before train histories were counted")
        free = ~sim.forced_picks(torch.from_numpy(offers))[0].numpy()
        distinct = np.sort(offers[free], axis=1)
        unique = np.diff(distinct, axis=1, prepend=0) > 0
        labels[0, 0] += np.bincount(distinct[unique] - 1, minlength=info.n)
        labels[0, 1] += np.bincount(picks[free], minlength=info.n)
    for pools, decks in builds.batches("train", a.draft_batch, limit=a.draft_limit):
        if time.monotonic() - start > a.budget_seconds:
            raise TimeoutError("encoder budget ended before train pools were counted")
        labels[1, 0] += pools.sum(0, dtype=np.int64)
        labels[1, 1] += np.minimum(pools, decks).sum(0, dtype=np.int64)
    train_seconds = time.monotonic()
    shared = a.encoder_layout == "shared"
    actor, builder = models.fit_card_vectors(printed, labels, shared=shared, steps=a.encoder_steps, seed=a.seed)
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    provenance = {
        "layout": a.encoder_layout,
        "premier": frozen.manifest["id"],
        "builder": builds.manifest["id"],
        "oracle": premier_data.file_digest(oracle),
        "features": cards.PRINTED_FEATURES,
        "steps": a.encoder_steps,
        "train_limit_per_task": a.draft_limit,
        "seed": a.seed,
        "counts_seconds": train_seconds - start,
    }
    if time.monotonic() - start > a.budget_seconds:
        raise TimeoutError("encoder fitting exceeded its elapsed budget")
    catalog_id = models.catalog_digest(info.names)
    artifacts = {}
    for role, vec in (("drafter", actor), ("builder", builder)):
        digest = models.encoding_digest(vec, catalog_id).hex()
        artifacts[role] = {"digest": digest, "bytes": vec.numel() * vec.element_size()}
        torch.save(
            {"version": 1, "names": info.names, "vectors": vec, "digest": digest, "provenance": provenance},
            out / f"{role}.pt",
        )
    premier.atomic_json(
        out / "report.json",
        {
            "provenance": provenance,
            "artifacts": artifacts,
            "elapsed_seconds": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


def transfer_inputs(snapshots, mode):
    from bolt import cards

    canon = {}
    for dataset in snapshots:
        for row in json.loads((dataset.path / "printed.json").read_text()):
            canon.setdefault(row["name"], row)
    names = sorted(canon)
    indexes = {key: i + 1 for i, key in enumerate(names)}
    static = SimpleNamespace(info=[{"name": n, "color": "".join(canon[n].get("colors") or [])} for n in names])
    if mode == "ids":
        features = np.empty((len(names), 0), dtype=np.float32)
    else:
        features = cards.printed_features(static, canon.values())
        if mode == "rules-text":
            features = np.concatenate((features, cards.rules_features(names, canon.values())), axis=1)
    maps = {
        dataset.manifest["id"]: np.asarray([0, *(indexes[n] for n in dataset.manifest["cards"])], dtype=np.int64)
        for dataset in snapshots
    }
    return names, features, maps


def transfer_pick_rows(model, dataset, mapping, packs, picked):
    from bolt import rl, sim

    offers = torch.from_numpy(mapping[packs])
    picks = torch.from_numpy(mapping[picked + 1] - 1)
    free = ~sim.forced_picks(offers)[0]
    logits, _, _ = rl.draft_sequence(model, offers, picks, layout=dataset.layout)
    logits, labels = logits[free], picks[free]
    return logits, labels


def transfer_report(model, dataset, mapping, known, args):
    bins = torch.zeros((3, 10, 3), dtype=torch.float64)
    totals = torch.zeros((3, 3), dtype=torch.float64)
    model.eval()
    known = torch.as_tensor(known, dtype=torch.bool)
    with torch.no_grad():
        for _, packs, picks in dataset.histories("val", args.draft_batch, limit=args.dev_limit):
            logits, labels = transfer_pick_rows(model, dataset, mapping, packs, picks)
            scores = logits.log_softmax(-1)
            loss = -scores.gather(1, labels[:, None]).squeeze(1)
            confidence, predicted = scores.max(-1)
            conf = confidence.exp()
            match = predicted == labels
            reprint = known[labels]
            for group, mask in enumerate((torch.ones_like(match), reprint, ~reprint)):
                totals[group] += torch.stack((mask.sum(), (match & mask).sum(), loss[mask].sum())).double()
                index = (conf[mask] * 10).long().clamp_max(9)
                values = torch.stack((torch.ones_like(conf[mask]), conf[mask], match[mask]), dim=1).double()
                bins[group].index_add_(0, index, values)
    return {
        group: {
            "picks": int(n),
            "agreement": correct / n if n else None,
            "log_loss": loss / n if n else None,
            "calibration_error": float((b[:, 1] - b[:, 2]).abs().sum() / n) if n else None,
        }
        for group, (n, correct, loss), b in zip(("all", "reprints", "unseen"), totals.tolist(), bins, strict=True)
    }


def transfer_fit(model, datasets, maps, args, opt, *, deadline, cursor, save):
    """Round-robin full histories. Resume only at a complete round across active sources."""
    model.train()
    if cursor is None:
        cursor = {"counts": [{"drafts": 0, "picks": 0, "batches": 0} for _ in datasets],
                  "active": list(range(len(datasets)))}  # fmt: skip
    counters, active = cursor["counts"], cursor["active"]
    batches = {
        i: islice(datasets[i].histories("train", args.draft_batch, rng=np.random.default_rng(args.seed)),
                  counters[i]["batches"], None)
        for i in active
    }  # fmt: skip
    limit = None if args.transfer_picks is None else args.transfer_picks // len(datasets)
    status = "complete"
    while active:
        if time.monotonic() >= deadline:
            status = "budget_reached"
            break
        for i in list(active):
            episode = next(batches[i], None)
            if episode is None:
                if limit is not None and counters[i]["picks"] < limit:
                    raise ValueError("source does not have the requested number of training decisions")
                active.remove(i)
                continue
            _, packs, picks = episode
            dataset = datasets[i]
            logits, labels = transfer_pick_rows(model, dataset, maps[dataset.manifest["id"]], packs, picks)
            if limit is not None:
                take = limit - counters[i]["picks"]
                logits, labels = logits[:take], labels[:take]
            if len(labels):
                loss = F.cross_entropy(logits, labels)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            counters[i]["drafts"] += len(picks)
            counters[i]["picks"] += len(labels)
            counters[i]["batches"] += 1
            if limit is not None and counters[i]["picks"] == limit:
                active.remove(i)
        save(cursor)
    return status, [{"drafts": row["drafts"], "picks": row["picks"]} for row in counters]


def transfer_adapt(model, target, mapping, opt, args, known, retention, retention_map, *, cursor, save):
    batches = iter(target.histories("train", args.draft_batch, rng=np.random.default_rng(args.seed + 1),
                                   limit=args.adapt_drafts[-1]))  # fmt: skip
    batch = None
    base, used, curve = cursor["seconds"], cursor["used"], cursor["curve"]
    start = time.monotonic()
    skipped = 0
    while skipped < used:
        _, packs, picks = next(batches)
        count = min(len(packs), used - skipped)
        skipped += count
        batch = packs[count:], picks[count:]

    def seconds():
        return base + time.monotonic() - start

    for mark in args.adapt_drafts[len(curve) :]:
        model.train()
        while used < mark:
            if batch is None or not len(batch[0]):
                episode = next(batches, None)
                if episode is None:
                    raise ValueError(f"not enough complete target drafts for adaptation to {mark}")
                batch = episode[1:]
            count = min(len(batch[0]), mark - used)
            logits, labels = transfer_pick_rows(model, target, mapping, batch[0][:count], batch[1][:count])
            if len(labels):
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(logits, labels).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            batch = batch[0][count:], batch[1][count:]
            used += count
            save({"used": used, "curve": curve, "seconds": seconds()})
        curve.append(
            {
                "drafts": mark,
                "elapsed_seconds": seconds(),
                "target": transfer_report(model, target, mapping, known, args),
                "retention": transfer_report(model, retention, retention_map, known, args),
            }
        )
        save({"used": used, "curve": curve, "seconds": seconds()}, force=True)
    return curve


def save_transfer_weights(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        torch.save(state, stream)
    Path(stream.name).replace(path)


def transfer_experiment(args):
    from bolt import cards, models, premier, premier_data, rl, sim

    pending = args.checkpoint.with_name(f"{args.checkpoint.stem}-pending.pt")
    adapted = args.checkpoint.with_name(f"{args.checkpoint.stem}-adapted.pt")
    paths = (args.out.resolve(), args.checkpoint.resolve(), pending.resolve(), adapted.resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("use distinct transfer report and checkpoint paths")
    if args.resume_transfer:
        if not pending.is_file() or (args.out.exists() and json.loads(args.out.read_text())["status"] == "complete"):
            raise ValueError("resume requires an unfinished transfer checkpoint")
    elif any(path.exists() for path in paths):
        raise ValueError("use new transfer output and checkpoint paths")
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.backends.mha.set_fastpath_enabled(False)
    sources = [premier_data.read_transfer(path) for path in args.transfer_sources]
    target = premier_data.read_transfer(args.transfer_target, splits=("val",))
    retention = next((s for s in sources if s.manifest["format"]["expansion"] == "FDN"), None)
    if args.transfer_retention:
        retention = premier_data.read_transfer(args.transfer_retention, splits=("val",))
    if retention is None or retention.manifest["format"]["expansion"] != "FDN":
        raise ValueError("include a frozen FDN retention set in --transfer-sources or --transfer-retention")
    if len({obj.manifest["format"]["expansion"] for obj in (*sources, target)}) != len(sources) + 1:
        raise ValueError("the target expansion must be held out and training expansions must differ")
    snapshots = [*sources, target, retention]
    if any(item.layout.rounds != sources[0].layout.rounds for item in snapshots):
        raise ValueError("use compatible three-pack source and target drafts")
    names, features, maps = transfer_inputs(snapshots, args.transfer_features)
    known = np.zeros(len(names) + 1, dtype=bool)
    for dataset in sources:
        known[maps[dataset.manifest["id"]][1:]] = True
    model = models.DraftTransformer(
        len(names), d=96, heads=4, layers=2, position_stride=15, rounds=sources[0].layout.rounds
    )
    model.card = models.TransferCards(features, known[1:], 96, args.transfer_features)
    target_map = maps[target.manifest["id"]]
    retention_map = maps[retention.manifest["id"]]
    identity = {
        "features": args.transfer_features, "feature_schema": cards.PRINTED_FEATURES,
        "text_schema": cards.TEXT_FEATURES if args.transfer_features == "rules-text" else None,
        "sources": [item.manifest["id"] for item in sources], "target": target.manifest["id"],
        "retention": retention.manifest["id"], "seed": args.seed, "draft_batch": args.draft_batch,
        "pick_budget": args.transfer_picks, "budget_seconds": args.budget_seconds,
        "catalog": models.catalog_digest(names).hex(), "outcome": "pick prediction only",
        "threads": args.threads, "lr": args.lr, "dev_limit": args.dev_limit,
        "adapt_drafts": args.adapt_drafts, "correction": args.transfer_correction,
        "save_every": args.transfer_save_every,
        "code": {Path(path).stem: file_digest(path)
                 for path in (__file__, cards.__file__, models.__file__, premier_data.__file__, rl.__file__, sim.__file__)},
    }  # fmt: skip
    result = {"identity": identity}
    state = None
    if args.resume_transfer:
        state = torch.load(pending, weights_only=True, map_location="cpu")
        if state["identity"] != identity or state["output"] != str(paths[0]):
            raise ValueError("transfer checkpoint does not match the frozen run")
        model.load_state_dict(state["model"])
        torch.set_rng_state(state["rng"])
        result.update(state["result"])

    def saver(phase, opt, elapsed=None):
        saved = time.monotonic()

        def save(cursor=None, *, force=False):
            nonlocal saved
            now = time.monotonic()
            if force or now - saved >= args.transfer_save_every:
                result["peak_rss_kib"] = max(
                    result.get("peak_rss_kib", 0), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                )
                save_transfer_weights(
                    pending,
                    {
                        "identity": identity,
                        "output": str(paths[0]),
                        "phase": phase,
                        "cursor": cursor,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict() if opt is not None else None,
                        "rng": torch.get_rng_state(),
                        "result": result,
                        "elapsed": elapsed(now) if elapsed is not None else None,
                    },
                )
                saved = now

        return save

    if state is None or state["phase"] == "source":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        spent = {"source_seconds": 0.0, "fit_seconds": 0.0} if state is None else state["elapsed"]
        cursor = None if state is None else state["cursor"]
        if state is not None:
            opt.load_state_dict(state["optimizer"])
        train_start = time.monotonic()

        def elapsed(now):
            return {"source_seconds": spent["source_seconds"] + now - start,
                    "fit_seconds": spent["fit_seconds"] + now - train_start}  # fmt: skip

        save = saver("source", opt, elapsed)
        save(cursor, force=True)
        status, training = transfer_fit(
            model, sources, maps, args, opt, deadline=start + args.budget_seconds - spent["source_seconds"],
            cursor=cursor, save=save,
        )  # fmt: skip
        source_picks = sum(row["picks"] for row in training)
        result.update(fit_status=status, training=training, **elapsed(time.monotonic()))
        if not source_picks or (args.transfer_picks is not None and source_picks != args.transfer_picks):
            premier.atomic_json(args.out, result | {"status": "incomplete_source_budget"})
            pending.unlink()
            return
        saver("fitted", None)(force=True)

    if "zero_shot" not in result:
        zero_start = time.monotonic()
        result["zero_shot"] = transfer_report(model, target, target_map, known[1:], args)
        result["before_adaptation_retention"] = transfer_report(model, retention, retention_map, known[1:], args)
        result["zero_shot_eval_seconds"] = time.monotonic() - zero_start
        save_transfer_weights(args.checkpoint, {"identity": identity, "names": names, "weights": model.state_dict()})
        premier.atomic_json(args.out, result | {"status": "zero_shot_complete"})
        saver("zero_shot", None)(force=True)
    if args.adapt_drafts:
        target = premier_data.read_transfer(args.transfer_target, splits=("train",))
        if target.manifest["id"] != identity["target"]:
            raise ValueError("target changed after zero-shot assessment")
        if args.transfer_correction:
            model.requires_grad_(False)
            model.card.identities.requires_grad_(True)
            model.card.adapt(torch.as_tensor(target_map[1:]))
        else:
            model.card.known[torch.as_tensor(target_map[1:])] = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        cursor = {"used": 0, "curve": [], "seconds": 0.0}
        if state is not None and state["phase"] == "adapt":
            opt.load_state_dict(state["optimizer"])
            cursor = state["cursor"]
        save = saver("adapt", opt)
        save(cursor, force=True)
        result["adaptation"] = transfer_adapt(
            model, target, target_map, opt, args, known[1:], retention, retention_map, cursor=cursor, save=save
        )
        save_transfer_weights(
            adapted,
            {
                "identity": identity,
                "names": names,
                "weights": model.state_dict(),
                "adapted": args.adapt_drafts[-1],
                "learned_id_correction": model.card.use_correction,
            },
        )
    result["peak_rss_kib"] = max(result["peak_rss_kib"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    premier.atomic_json(args.out, result | {"status": "complete"})
    pending.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="mlp")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-wr", type=float, default=0.0, help="train only on drafters at/above this win-rate bucket")
    ap.add_argument("--limit", type=int, default=0, help="train on the first N picks only (smoke test)")
    ap.add_argument("--init", default="", help="start from this checkpoint (fine-tuning)")
    ap.add_argument("--name", default="", help="results/checkpoint name (default: the model name)")
    ap.add_argument("--premier", type=Path, help="ordered Premier freeze instead of legacy pick arrays")
    ap.add_argument("--history-mode", choices=("prefix", "state"), default="prefix")
    ap.add_argument("--auxiliary", choices=("none", "wheel", "maindeck", "future"), default="none")
    ap.add_argument("--builder-data", type=Path)
    ap.add_argument("--encoder-layout", choices=("shared", "separate"), help="fit train-only catalog vectors")
    ap.add_argument("--encoder-steps", type=int, default=200)
    ap.add_argument("--oracle", type=Path, help="printed metadata (rules text is not used)")
    ap.add_argument("--card-encoder", type=Path, help="package pretrained catalog vectors in the drafter")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--draft-batch", type=int, default=4)
    ap.add_argument("--draft-limit", type=int)
    ap.add_argument("--dev-limit", type=int)
    ap.add_argument("--budget-seconds", type=float, default=3600)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-transfer", type=Path, help="prepare pick-only histories from a local 17Lands draft file")
    ap.add_argument("--set", dest="expansion", type=str)
    ap.add_argument("--pack-picks", type=int, choices=(13, 14, 15))
    ap.add_argument("--transfer-sources", type=Path, nargs="+")
    ap.add_argument("--transfer-target", type=Path)
    ap.add_argument("--transfer-retention", type=Path)
    ap.add_argument("--transfer-features", choices=("ids", "printed", "rules-text"), default="printed")
    ap.add_argument("--transfer-picks", type=int, help="equal total decisions; omit for elapsed matching")
    ap.add_argument("--adapt-drafts", type=int, nargs="*", default=[1000, 5000])
    ap.add_argument(
        "--resume-transfer", action="store_true", help="resume this exact transfer run from its pending checkpoint"
    )
    ap.add_argument("--transfer-save-every", type=float, default=60, help="transfer checkpoint interval in seconds")
    ap.add_argument(
        "--transfer-correction", action="store_true", help="adapt only the zero-initialized card correction"
    )
    a = ap.parse_args()
    if a.freeze_transfer:
        from bolt import premier_data, sim

        if not a.pack_picks or not a.out or not a.oracle or not a.expansion:
            ap.error("transfer freeze requires --set, --pack-picks, --oracle and --out")
        layout = sim.DraftFormat(a.pack_picks)
        manifest = premier_data.freeze_transfer(a.out, a.freeze_transfer, a.oracle, a.expansion.upper(), layout,
                                                 limit=a.limit or None)  # fmt: skip
        print(json.dumps({"id": manifest["id"], "counts": manifest["counts"], "scope": manifest["scope"]}))
        return
    if a.transfer_sources:
        if not 1 <= len(a.transfer_sources) <= 2 or not a.transfer_target or not a.out or not a.checkpoint:
            ap.error("supply one or two sources, a withheld target, and report and checkpoint paths")
        if (
            min(a.budget_seconds, a.draft_batch, a.threads, a.lr, a.transfer_save_every) <= 0 or a.seed < 0
            or not all(np.isfinite(x) for x in (a.budget_seconds, a.lr, a.transfer_save_every))
            or a.adapt_drafts != sorted(set(a.adapt_drafts)) or any(n < 1 for n in a.adapt_drafts)
            or (a.transfer_picks is not None and (a.transfer_picks <= 0 or a.transfer_picks % 2))
        ):  # fmt: skip
            ap.error("use a positive even optional pick budget and increasing adaptation milestones")
        transfer_experiment(a)
        return
    if a.premier:
        counts = (a.draft_batch, a.threads, a.epochs, a.budget_seconds, a.lr, a.encoder_steps)
        if min(counts) <= 0 or any(x is not None and x <= 0 for x in (a.draft_limit, a.dev_limit)) or a.seed < 0:
            ap.error("use positive Premier budgets and counts and a nonnegative seed")
        if a.encoder_layout:
            if not a.out or not a.builder_data or a.out.exists():
                ap.error("encoder fitting needs --builder-data and a new --out directory")
            premier_encoder(a)
        else:
            if not a.out or not a.checkpoint or (a.auxiliary == "maindeck" and not a.builder_data):
                ap.error("Premier imitation needs --out and --checkpoint; maindeck also needs --builder-data")
            premier_imitation(a)
        return
    if a.encoder_layout or a.card_encoder:
        ap.error("card encoder experiments require --premier")
    name = a.name or a.model

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cards = load_cards()
    picks = load_picks()
    train = subset(picks, (picks["split"] == "train") & (picks["user_wr"] >= a.min_wr))
    if a.limit:
        train = subset(train, np.arange(len(train["pick"])) < a.limit)
    val, test = subset(picks, picks["split"] == "val"), subset(picks, picks["split"] == "test")
    tt, tv, tte = tensors(train), tensors(val), tensors(test)
    print(f"{a.model} on {device}: train {len(train['pick']):,}  val {len(val['pick']):,}  test {len(test['pick']):,}")

    model = MODELS[a.model](len(cards)).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device))
        print(
            f"fine-tuning from {a.init}; before: val acc {float((predict(model, tv, device) == val['pick']).mean()):.1%}"
        )
    print(f"params {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train["pick"]) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)

    history, step, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        run = 0.0
        for b in batches(tt, a.bs, device, True, rng):
            loss = F.cross_entropy(model(b["pool"], b["pack"], b["pack_number"], b["pick_number"]), b["pick"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run += loss.item() if step % 50 == 0 else 0
            if step % 1000 == 0:
                print(f"  step {step}/{steps}  loss {run / 20:.3f}  {time.time() - t0:.0f}s", flush=True)
                run = 0.0
        val_acc = float((predict(model, tv, device) == val["pick"]).mean())
        history.append({"epoch": ep + 1, "val_acc": val_acc, "seconds": round(time.time() - t0)})
        print(f"epoch {ep + 1}: val acc {val_acc:.1%}", flush=True)

    r = report(name, predict(model, tte, device), test)
    r.update(history=history, args=vars(a))
    out = DATA.parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(r, indent=1))
    ck = DATA.parent / "checkpoints"
    ck.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ck / f"{name}.pt")


def _sample(data, n, rng, offset=0):
    packs, picks = data
    if n > len(picks):
        raise ValueError(f"requested {n} drafts but only {len(picks)} available; increase --rows")
    indices = rng.choice(len(picks), n, replace=False)
    offers = torch.from_numpy(packs[indices]).long()
    chosen = torch.from_numpy(picks[indices]).long()
    if offset:
        offers[offers != 0] += offset
        chosen[chosen >= 0] += offset
    return offers, chosen


def _decisions(model, packs, picks):
    logits = model.history_logits(packs, picks)
    # A padded position has no offers. Give it one neutral slot so its loss is zero.
    logits[:, :, 0].masked_fill_(picks == -1, 0)
    labels = (packs == picks.unsqueeze(-1) + 1).long().argmax(-1)
    free = logits.isfinite().sum(-1) > 1
    loss = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    return loss, (logits.argmax(-1) == labels) & free, free


def _fit(model, opt, data, start, end, seed):
    t = time.monotonic()
    rng = torch.Generator().manual_seed(seed)
    for _ in range(2):
        for idx in (start + torch.randperm(end - start, generator=rng)).split(8):
            loss, _, free = _decisions(model, data[0][idx], data[1][idx])
            opt.zero_grad(set_to_none=True)
            (loss.sum() / free.sum().clamp_min(1)).backward()
            opt.step()
    return time.monotonic() - t


@torch.no_grad()
def _measure(model, val):
    rows = []
    for packs, picks in zip(val[0].split(64), val[1].split(64), strict=True):
        loss, hit, free = _decisions(model, packs, picks)
        rows.append(torch.stack((hit.sum(1), loss.sum(1), free.sum(1)), dim=1))
    return torch.cat(rows).numpy().astype(float)


def _curve(rows):
    # Keep whole drafts paired and resample the same seeds for both arms.
    out = {}
    for budget, arms in rows.items():
        totals = {name: np.stack(values) for name, values in arms.items()}
        counts = totals["scratch"][0, :, 2]
        denom = counts.sum()
        metrics = {"decisions": int(denom), "drafts": len(counts)}
        for name, values in totals.items():
            acc, loss = values[:, :, :2].sum(1).mean(0) / denom
            metrics[name] = {"accuracy": acc, "nll": loss}
        diff = totals["transfer"][:, :, 0] - totals["scratch"][:, :, 0]
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(2000):
            seeds = rng.integers(len(diff), size=len(diff))
            drafts = rng.integers(len(counts), size=len(counts))
            samples.append(diff[seeds][:, drafts].mean(0).sum() / counts[drafts].sum())
        metrics["gain_by_seed"] = (diff.sum(1) / denom).tolist()
        metrics["gain_95"] = np.quantile(samples, [0.025, 0.975]).tolist()
        out[budget] = metrics
    return out


def _experiment(args, datasets, target):
    features, histories = datasets[target]
    sources = [code for code in datasets if code != target]
    shared = torch.cat([datasets[s][0] for s in sources])
    val = tuple(torch.from_numpy(a).long() for a in histories["val"])
    rows = {n: {k: [] for k in ("id", "scratch", "transfer")} for n in [0, *args.budgets]}
    timings = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        train = _sample(histories["train"], args.budgets[-1], rng)
        offset, parts = 0, []
        for code in sources:
            facts, data = datasets[code]
            parts.append(_sample(data["train"], args.source, rng, offset))
            offset += len(facts)
        pretrain = tuple(torch.cat(x) for x in zip(*parts, strict=True))
        torch.manual_seed(seed)
        source = OraclePoolMLP(shared)
        scratch = source.adapt(features)
        seconds = {
            "pretrain": _fit(
                source, torch.optim.AdamW(source.parameters(), lr=args.lr), pretrain, 0, len(pretrain[0]), seed
            )
        }
        models = {"id": PoolMLP(len(features), d=32), "scratch": scratch, "transfer": source.adapt(features)}
        for name, model in models.items():
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            start = 0
            seconds[name] = []
            for end, arms in rows.items():
                if end:
                    seconds[name].append(_fit(model, opt, train, start, end, seed + end))
                    if args.save:
                        frozen = model.as_pool_mlp() if isinstance(model, OraclePoolMLP) else model
                        torch.save(frozen.state_dict(), args.out / f"{target}-{seed}-{end}-{name}.pt")
                arms[name].append(_measure(model, val))
                start = end
        timings.append(seconds)
        print(target, seed, seconds, flush=True)
    return {"sources": sources, "seconds": timings, "curve": _curve(rows)}


def transfer():
    ap = argparse.ArgumentParser(
        description="Leave one Premier set out; compare ID, Oracle scratch and Oracle transfer."
    )
    ap.add_argument(
        "--root", type=Path, default=DATA.parent, help="contains data/raw draft CSV.gz and assets/*_oracle.json"
    )
    ap.add_argument("--sets", nargs="+", default=["FDN", "DFT", "TDM", "EOE"])
    ap.add_argument("--rows", type=int, default=16384 * 42, help="row prefix per archive")
    ap.add_argument("--source", type=int, default=2048, help="training drafts per source set")
    ap.add_argument("--budgets", type=int, nargs="+", default=[128, 1024, 8192], help="cumulative target drafts")
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--save", action="store_true", help="save folded PoolMLP checkpoints for field evaluation")
    ap.add_argument("--out", type=Path, required=True, help="new experiment directory")
    args = ap.parse_args(sys.argv[2:])
    if len(set(args.sets)) != len(args.sets) or len(args.sets) < 2:
        ap.error("need at least two distinct expansions")
    if args.budgets != sorted(set(args.budgets)) or min(args.rows, args.source, *args.budgets) < 1:
        ap.error("positive sizes and strictly increasing budgets required")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        ap.error("need distinct nonnegative seeds")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    report_data = {
        "config": {k: v for k, v in vars(args).items() if k not in ("root", "out")},
        "torch": str(torch.__version__),
        "inputs": {},
        "targets": {},
    }
    datasets = {}
    for code in args.sets:
        path = args.root / "data/raw" / f"draft_data_public.{code}.PremierDraft.csv.gz"
        oracle = args.root / "assets" / f"{code}_oracle.json"
        cards, histories, info = draft_histories(path, code, args.rows)
        records = {c["name"]: c for c in json.loads(oracle.read_text())}
        datasets[code] = oracle_features([records[c] for c in cards]), histories
        report_data["inputs"][code] = {**info, "oracle": file_digest(oracle), "cards": cards}
        print(code, info["counts"], flush=True)
    for code in args.sets:
        result = _experiment(args, datasets, code)
        report_data["targets"][code] = result
        atomic_json(args.out / "picks.json", report_data)
        print(code, result["curve"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["transfer"]:
        transfer()
    else:
        main()
