"""No-game diagnostics and paired Premier evaluation on cached drafter pools."""

from collections import Counter
from math import comb
from time import monotonic

import numpy as np

from .cards import COLORS
from .data import ROOT
from .deck_builder import basic_ids, candidate_scores, legal_deck, legal_rows
from .premier import TreeMeter, deck_ids, paired_legs, play_legs, score, tree_rss_mib
from .premier_data import file_digest
from .sim import PACK, ROUNDS, SEATS, keyed_seed


def builder_code_identity():
    return {
        name: file_digest(ROOT / "src/bolt" / name)
        for name in ("deck_builder.py", "builder_eval.py", "deck_strength.py")
    }


def playable_mask(cards, catalog):
    return np.array([name in catalog.supported for name in cards.names], dtype=bool)


def _sources(cards):
    sources = np.zeros((cards.n, len(COLORS)), dtype=np.int16)
    for i, entry in enumerate(cards.info):
        if cards.land[i]:
            sources[i] = [c in entry.get("produces", "") for c in COLORS]
    for i, card in enumerate(basic_ids(cards)):
        sources[card, i] = 1
    return sources


def offline_report(batches, build, cards, *, allowed=None):
    """Summarize human agreement and time count-in to legal count-out, with no engine games."""
    meter = TreeMeter(interval=0.02)
    baseline = tree_rss_mib()
    meter.start()
    totals = Counter()
    latencies = []
    normal = basic_ids(cards)
    nonbasic = np.ones(cards.n, dtype=bool)
    nonbasic[normal] = False
    sources = _sources(cards)
    try:
        for pools, human in batches:
            start = monotonic()
            built = build(pools)
            ms = 1000 * (monotonic() - start)
            latencies.append(ms)
            if built.shape != human.shape:
                raise ValueError("builder returned a deck array with the wrong shape")
            built = built.astype(np.int16) if built.dtype.kind in "iu" else built
            available = pools[:, nonbasic] > 0
            kept, target = built[:, nonbasic], human[:, nonbasic]
            lands, human_lands = built[:, cards.land].sum(1), human[:, cards.land].sum(1)
            mana, human_mana = built @ sources, human @ sources
            totals.update(
                pools=len(pools),
                legal=int(legal_rows(built, pools, cards, allowed=allowed).sum()),
                comparable=int(available.sum()),
                inclusion=int((((kept > 0) == (target > 0)) & available).sum()),
                copies=int(((kept == target) & available).sum()),
                overlap=int(np.minimum(kept, target).sum()),
                human_nonbasic=int(target.sum()),
                exactly=int((built == human).all(1).sum()),
                land_exact=int((lands == human_lands).sum()),
                land_error=int(np.abs(lands - human_lands).sum()),
                basic_exact=int((built[:, normal] == human[:, normal]).all(1).sum()),
                basic_error=int(np.abs(built[:, normal] - human[:, normal]).sum()),
                source_error=int(np.abs(mana - human_mana).sum()),
            )
    finally:
        peak = meter.stop()
    n = totals["pools"]
    if not n:
        raise ValueError("no builder examples in the requested split")
    return {
        "pools": n,
        "legality": totals["legal"] / n,
        "nonbasic_inclusion_accuracy": totals["inclusion"] / max(totals["comparable"], 1),
        "nonbasic_copy_accuracy": totals["copies"] / max(totals["comparable"], 1),
        "human_nonbasic_copy_recall": totals["overlap"] / max(totals["human_nonbasic"], 1),
        "exact_deck_share": totals["exactly"] / n,
        "exact_land_count_share": totals["land_exact"] / n,
        "land_count_mae": totals["land_error"] / n,
        "exact_basic_vector_share": totals["basic_exact"] / n,
        "basic_count_mae_per_color": totals["basic_error"] / (n * len(COLORS)),
        "mana_source_mae_per_color": totals["source_error"] / (n * len(COLORS)),
        "inference_ms_per_deck": sum(latencies) / n,
        "inference_batch_p95_ms": float(np.percentile(latencies, 95)),
        "baseline_tree_rss_mib": baseline,
        "peak_tree_rss_mib": peak,
    }


def _deck_audit(decks, cards):
    lands = decks[:, cards.land].sum(1)
    has = (decks[:, ~cards.land] @ cards.colors[~cards.land]) > 0
    lacks_source = has & ((decks @ _sources(cards)) == 0)
    colors = Counter("".join(c for c, used in zip(COLORS, row, strict=True) if used) or "colorless" for row in has)
    # Exact seven-card opening hand probability: a deck-composition diagnostic,
    # not an observed in-game mana failure rate or a mulligan model.
    few_lands = [(comb(40 - int(k), 7) + int(k) * comb(40 - int(k), 6)) / comb(40, 7) for k in lands]
    return {
        "spell_color_groups": dict(colors),
        "three_plus_spell_colors": int((has.sum(1) >= 3).sum()),
        "decks_with_no_source_for_spell_color": int(lacks_source.any(1).sum()),
        "lands": dict(Counter(str(x) for x in lands.tolist())),
        "mean_opening_seven_at_most_one_land_probability": float(np.mean(few_lands)),
    }


def cached_pool(record, cards):
    pick = np.asarray(record["pools"])
    if (
        pick.shape != (SEATS, PACK * ROUNDS)
        or pick.dtype.kind not in "iu"
        or (pick < 1).any()
        or (pick > cards.n).any()
    ):
        raise ValueError("cached pools must contain every catalog-ordered Premier pick")
    return np.bincount(pick[0], minlength=cards.n + 1)[1:]


def select_build(proposed, scorer):
    """Choose the same pregame build in evaluation and subsequent drafter training."""
    if scorer is None:
        return next(iter(proposed)), None
    names, decks = zip(*proposed.items(), strict=True)
    ranking = candidate_scores(scorer, np.stack(decks))
    return names[int(ranking.argmax())], ranking


def paired_report(
    tables,
    field,
    records,
    model,
    cards,
    *,
    allowed=None,
    scorer=None,
    seed=0,
    steps=1,
    play,
    identity,
    cache=None,
    batch=32,
):
    """Compare a pregame shortlist winner and exploration against the incumbent on each pool."""
    if not tables or set(records) != {t["id"] for t in tables}:
        raise ValueError("cached drafter tables differ from the frozen development panel")
    rows = {label: [] for label in ("incumbent", "challenger", "exploration")}
    lists = {label: [] for label in rows}
    candidates = {}
    selected = Counter()
    start = monotonic()
    for table in tables:
        key = table["id"]
        record = records[key]
        if record["table"] != key:
            raise ValueError("cached pool has a mismatched table ID")
        pool, control = cached_pool(record, cards), np.asarray(record["deck_counts"])
        proposed = model.candidates(
            pool, incumbent=control, allowed=allowed, scorer=scorer, seed=keyed_seed(seed, "builder", key), steps=steps
        )
        if (
            len(proposed) > 4
            or not all(legal_deck(d, pool, cards, allowed=allowed) for d in proposed.values())
            or not np.array_equal(proposed["incumbent"], control)
        ):
            raise ValueError("builder proposal violates the paired deck contract")
        choice, ranking = select_build(proposed, scorer)
        selected[choice] += 1
        if "exploration" not in proposed:
            raise ValueError("could not generate a distinct exploration deck")
        for label, deck in (
            ("incumbent", control),
            ("challenger", proposed[choice]),
            ("exploration", proposed["exploration"]),
        ):
            rows[label].extend(paired_legs(table, deck_ids(deck), field))
            lists[label].append(deck)
        candidates[key] = {
            "selected": choice,
            "decks": {k: v.tolist() for k, v in proposed.items()},
            "scores": ranking.tolist() if ranking is not None else None,
        }
    build_seconds = monotonic() - start
    start = monotonic()
    played = play_legs(
        [leg for legs in rows.values() for leg in legs], play, identity=identity, cache=cache, batch=batch
    )
    n = len(rows["incumbent"])
    played = {label: played[i * n : (i + 1) * n] for i, label in enumerate(rows)}
    report = {
        "pool_count": len(tables),
        "search_seconds": build_seconds,
        "game_seconds": monotonic() - start,
        "selected": dict(selected),
        "candidates": candidates,
        "scores": {k: score(arm, played["incumbent"], tables) for k, arm in played.items()},
        "decks": {label: _deck_audit(np.stack(ds), cards) for label, ds in lists.items()},
    }
    return report, played


def outcome_batches(
    data,
    split,
    field,
    model,
    cards,
    *,
    allowed,
    scorer,
    play,
    identity,
    cache,
    deals,
    seed,
    pool_batch,
    game_batch,
    limit,
):
    """Schedule independent same-split opponents for human and (optionally) generated lists."""
    ids = sorted(field)
    field_index = {key: i for i, key in enumerate(ids)}
    if len(ids) < 2:
        raise ValueError("need at least two field decks to exclude the source draft")
    for source, pools, human in data.batches(split, pool_batch, limit=limit, with_ids=True):
        labels, legs = [], []
        for key, pool, deck in zip(source.tolist(), pools, human, strict=True):
            schedule = keyed_seed(seed, "builder-strength", split, key)
            skip = field_index.get(key, len(ids))
            available = len(ids) - (key in field_index)
            opponents = [keyed_seed(schedule, "field", i) % available for i in range(deals)]
            table = {"id": key, "seed": schedule, "deals": [ids[i + (i >= skip)] for i in opponents]}
            decks = {"human": deck}
            if model is not None:
                decks.update(model.candidates(pool, allowed=allowed, scorer=scorer, seed=schedule))
            for label, deck in decks.items():
                labels.extend([label] * (2 * deals))
                legs.extend(paired_legs(table, deck_ids(deck), field))
        played = play_legs(legs, play, identity=identity, cache=cache, batch=game_batch)
        yield list(zip(labels, played, strict=True))
