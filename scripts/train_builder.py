"""Prepare Stage 4 data and train independent builder or strength checkpoints."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

# isort: split
from bolt.builder_data import freeze_builder, read_builder
from bolt.data import DATA, ROOT
from bolt.deck_builder import DeckBuilder
from bolt.deck_strength import DeckStrength, OutcomeData, prediction_metrics
from bolt.judge import SKILL_REF
from bolt.play_arena import Catalog
from bolt.premier_data import read_frozen

# isort: split
from bolt.builder_checkpoint import save
from bolt.cards import CardInfo
from bolt.premier import RELEASED, atomic_json, load_draft_weights


def _finite(value):
    if not torch.isfinite(value).all():
        raise ValueError("non-finite Stage 4 training or validation value")
    return value


def supervised(a, cards, catalog):
    from bolt import models

    start = time.monotonic()
    deadline = start + getattr(a, "budget_seconds", float("inf"))
    data = read_builder(a.data, cards, catalog)
    model = DeckBuilder(cards)
    encoder = None
    if getattr(a, "card_encoder", None):
        artifact = torch.load(a.card_encoder, map_location="cpu", weights_only=True)
        models.use_card_vectors(model, artifact, cards.names, padded=False)
        encoder = {"digest": artifact["digest"], "provenance": artifact["provenance"]}
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        stats = {}
        for split in ("train", "val"):
            train = split == "train"
            model.train(train)
            loss_sum, n = 0.0, 0
            with torch.set_grad_enabled(train):
                for pools, decks in data.batches(split, a.batch, rng=rng if train else None, limit=a.limit):
                    if time.monotonic() >= deadline:
                        print(json.dumps({"status": "budget_reached", "elapsed_seconds": time.monotonic() - start}))
                        return
                    loss = _finite(model.loss(pools, decks))
                    if train:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    loss_sum += float(loss.detach()) * len(pools)
                    n += len(pools)
            if not n:
                raise ValueError(f"no builder rows in {split}")
            stats[f"{split}_loss"] = loss_sum / n
        if stats["val_loss"] < best:
            best = stats["val_loss"]
            save(
                a.out,
                model,
                "builder",
                cards,
                catalog,
                provenance={
                    "dataset": data.manifest["id"],
                    "premier": data.manifest["premier"],
                    "scope": data.manifest["scope"],
                    "epoch": epoch,
                    "seed": a.seed,
                    "limit_per_split": a.limit,
                    "encoder": encoder,
                    "elapsed_seconds": time.monotonic() - start,
                    **stats,
                },
            )
        print(json.dumps({"epoch": epoch, **stats}), flush=True)


def _strength_validation(model, judge, data, pilots, batch):
    loss, rows = [], []
    with torch.inference_mode():
        for source in data:
            pilot = pilots.index(source.manifest["pilot_id"])
            for p0, p1, first, won, kind in source.batches(batch):
                p0, p1 = (torch.as_tensor(p, dtype=torch.float32) for p in (p0, p1))
                first = torch.as_tensor(first, dtype=torch.float32)
                logits = _finite(model(p0, p1, first, pilot))
                skill = torch.full_like(first, SKILL_REF)
                legacy = judge(p0, skill, 1 - first) - judge(p1, skill, first)
                rows.append((logits.numpy(), legacy.numpy(), won, kind))
                loss.append(
                    F.binary_cross_entropy_with_logits(logits, torch.as_tensor(won).float(), reduction="sum").item()
                )
    if not rows:
        raise ValueError("no held-out decisive outcomes")
    logits, legacy, won, kind = (np.concatenate(r) for r in zip(*rows, strict=True))
    # Both model and legacy judge see the same decks and play order in each held-out stratum.
    masks = {"all": np.ones(len(won), dtype=bool), "human": kind == "human", "generated": kind != "human"}
    return sum(loss) / len(won), {
        group: {
            "learned": prediction_metrics(logits[mask], won[mask]),
            "old_judge": prediction_metrics(legacy[mask], won[mask]),
        }
        for group, mask in masks.items()
        if mask.any()
    }


def strength(a, cards, catalog):
    training = [OutcomeData(p, cards, catalog) for p in a.train_games]
    validation = [OutcomeData(p, cards, catalog) for p in a.val_games]
    train_ids = [d.manifest["id"] for d in training]
    val_ids = [d.manifest["id"] for d in validation]
    if (
        len(set(train_ids)) != len(train_ids)
        or len(set(val_ids)) != len(val_ids)
        or any(d.manifest["split"] != "train" for d in training)
        or any(d.manifest["split"] != "val" for d in validation)
    ):
        raise ValueError("pass unique train and validation outcome datasets to their matching splits")
    if len({(d.manifest["source"]["premier"], d.manifest["source"]["scope"]) for d in training + validation}) != 1:
        raise ValueError("outcome datasets must share one frozen Premier snapshot and scope")
    pilots = sorted({d.manifest["pilot_id"] for d in training})
    if {d.manifest["pilot_id"] for d in validation} != set(pilots):
        raise ValueError("each training pilot needs held-out validation games under the same protocol")
    model = DeckStrength(cards.n, pilots)
    judge, judge_info = load_draft_weights(a.judge, cards.n, expected=RELEASED["judge_b"], judge=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        count, total = 0, 0.0
        model.train()
        for i in rng.permutation(len(training)):
            data = training[i]
            pilot = pilots.index(data.manifest["pilot_id"])
            for p0, p1, first, won, _ in data.batches(a.batch, rng=rng):
                logits = model(*(torch.as_tensor(x) for x in (p0, p1, first)), pilot)
                loss = _finite(F.binary_cross_entropy_with_logits(logits, torch.as_tensor(won).float()))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                count += len(won)
                total += loss.item() * len(won)
        value, metrics = _strength_validation(model.eval(), judge, validation, pilots, a.batch)
        if value < best:
            best = value
            provenance = {
                "train": train_ids,
                "val": val_ids,
                "judge": judge_info,
                "premier": training[0].manifest["source"]["premier"],
                "scope": training[0].manifest["source"]["scope"],
                "epoch": epoch,
                "seed": a.seed,
                "validation": metrics,
            }
            save(a.out, model, "strength", cards, catalog, provenance=provenance)
            atomic_json(a.out.with_suffix(".validation.json"), provenance)
        print(json.dumps({"epoch": epoch, "train_loss": total / count, "val_loss": value}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="mode", required=True)
    prepare = commands.add_parser("prepare", help="join frozen histories to exact initial human lists")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--game-data", type=Path, default=DATA / "raw/game_data_public.FDN.PremierDraft.csv.gz")
    supervised_parser = commands.add_parser("supervised", help="fit on train, select by human validation loss")
    supervised_parser.add_argument("--data", type=Path, required=True)
    supervised_parser.add_argument("--limit", type=int, help="limit examples per split per epoch for a small run")
    supervised_parser.add_argument(
        "--card-encoder", type=Path, help="package pretrained catalog vectors in the builder"
    )
    supervised_parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    strength_parser = commands.add_parser("strength", help="fit on simulated outcomes and compare with judge B")
    strength_parser.add_argument("--train-games", type=Path, nargs="+", required=True)
    strength_parser.add_argument("--val-games", type=Path, nargs="+", required=True)
    strength_parser.add_argument("--judge", type=Path, default=ROOT / "checkpoints/judge_b.pt")
    for p in (prepare, supervised_parser, strength_parser):
        p.add_argument("--out", type=Path, required=True)
    for p in (supervised_parser, strength_parser):
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--epochs", type=int, default=5)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.out.exists():
        ap.error("use a new output path")
    cards, catalog = CardInfo(), Catalog.engine()
    if a.mode == "prepare":
        data = freeze_builder(a.out, read_frozen(a.manifest, catalog), a.game_data, cards, catalog)
        print(json.dumps({k: data[k] for k in ("id", "scope", "counts", "ranks")}, indent=2))
    else:
        if min(a.threads, a.batch, a.epochs, a.lr, getattr(a, "budget_seconds", float("inf"))) <= 0 or a.seed < 0:
            ap.error("use positive threads, batch, epochs and rate, and a nonnegative seed")
        torch.set_num_threads(a.threads)
        torch.manual_seed(a.seed)
        (supervised if a.mode == "supervised" else strength)(a, cards, catalog)


if __name__ == "__main__":
    main()
