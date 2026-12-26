"""Versioned deck, split, and crossed-deal contracts for the Limited player arena."""

import csv
import gzip
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

PANELS = ("development", "confirmation", "transfer")
VERSION = 1


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Catalog:
    names: tuple[str, ...]
    supported: frozenset[str]
    entries: tuple[tuple[str | None, str, bool], ...] = ()

    @cached_property
    def indices(self):
        if not self.entries:
            return {"FDN": {n: i for i, n in enumerate(self.names) if n in self.supported}}
        by_set = defaultdict(dict)
        for i, (expansion, name, playable) in enumerate(self.entries):
            if playable:
                by_set[expansion][name] = i
        return dict(by_set)

    def names_for(self, expansion):
        if expansion not in self.indices:
            raise ValueError(f"the engine has no playable catalog for {expansion}")
        return self.indices[expansion].keys()

    @cached_property
    def revision(self):
        return fingerprint(self.entries) if self.entries else self.revision_for({"FDN"})

    def revision_for(self, expansions):
        if expansions <= {"FDN"}:
            return fingerprint([self.names, sorted(self.supported)])
        return self.revision

    @staticmethod
    def check_network(net, decks):
        """ID embeddings have no meaningful representation for unseen expansions."""
        if (
            net is not None
            and not net.mechanics_version
            and any(c >= net.config["n_cards"] for deck in decks for c in deck)
        ):
            raise ValueError("checkpoint uses learned card IDs; Tarkir requires a shared mechanics checkpoint")

    @classmethod
    def engine(cls):
        import bolt_engine as be

        return cls(tuple(be.card_names()), frozenset(be.supported()), tuple(be.catalog_entries()))


def game_lists(path, cards_path, expansion):
    """Read the prepared 17Lands main decks, not opening hands or sideboards."""
    import numpy as np

    names = json.loads(Path(cards_path).read_text())
    with np.load(path, allow_pickle=False) as data:
        counts, draft = data["deck"], data["draft_key"]
        if counts.shape != (len(draft), len(names)) or counts.dtype.kind not in "iu":
            raise ValueError("17Lands deck arrays do not match their card catalog")
        if np.any(counts < 0):
            raise ValueError("17Lands deck counts must be nonnegative")
        for row, group in zip(counts, draft, strict=True):
            cards = tuple(names[i] for i in row.nonzero()[0] for _ in range(row[i]))
            yield expansion, "17lands", str(group), cards


def csv_main_decks(path, expansion, limit):
    """Read exactly the requested complete game rows, ignoring sideboards and hand counts."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        columns = [(i, name.removeprefix("deck_")) for i, name in enumerate(header) if name.startswith("deck_")]
        if not columns:
            raise ValueError("dataset has no main-deck columns")
        set_col, draft_col, colors_col = (header.index(name) for name in ("expansion", "draft_id", "main_colors"))
        n = 0
        for n, row in enumerate(itertools.islice(reader, limit), 1):
            if len(row) != len(header) or row[set_col] != expansion:
                raise ValueError(f"row {n} is incomplete or not from {expansion}")
            try:
                counts = tuple((name, count) for i, name in columns if (count := float(row[i])))
            except ValueError:
                raise ValueError(f"row {n} has a card count that is not a number") from None
            if any(not count.is_integer() or count < 0 for _, count in counts):
                raise ValueError(f"row {n} has a negative or fractional card count")
            yield row[draft_col], row[colors_col], tuple((name, int(count)) for name, count in counts)
        if n != limit:
            raise ValueError(f"expected {limit} rows, read {n}")


def csv_game_lists(path, expansion, limit):
    for draft, _, counts in csv_main_decks(path, expansion, limit):
        yield expansion, "17lands", draft, tuple(name for name, count in counts for _ in range(count))


def families_in(cards, aliases):
    return {aliases.get(name, name) for name in cards}


def build_manifest(rows, catalog, *, seed, panel_sizes, held_out=(), families=None, scope="benchmark"):
    """Freeze by source group before dealing. Deduplicate by canonical multiset, not game row."""
    aliases = dict(families or {})
    withheld = set(held_out)
    lists = defaultdict(set)
    transfer_groups = set()
    game_rows = 0
    for expansion, source, group, cards in rows:
        if not expansion or not source or not group:
            raise ValueError("source rows must identify expansion, provider, and draft/table group")
        game_rows += 1
        cards = tuple(sorted(cards))
        lists[expansion, cards].add((source, group))
        if families_in(cards, aliases) & withheld:
            transfer_groups.add((expansion, group))

    def split_of(expansion, group):
        if (expansion, group) in transfer_groups:
            return "transfer"
        rank = int(fingerprint([seed, expansion, group])[:8], 16) % 100
        return "confirmation" if rank < 20 else "development" if rank < 40 else "train"

    by_pool = defaultdict(list)
    expansions = {expansion for expansion, _ in lists}
    playable = {expansion: catalog.names_for(expansion) for expansion in expansions}
    # An unsupported list cannot leak between panels or disqualify its supported counterpart.
    expansions_by_deck = Counter(
        cards for expansion, cards in lists if len(cards) >= 40 and not set(cards) - playable[expansion]
    )
    unsupported = Counter()
    rejected = []
    kept = {}
    for (expansion, cards), provenance in sorted(lists.items()):
        deck_id = fingerprint([expansion, cards])
        groups = sorted({group for _, group in provenance})
        sources = [{"source": source, "group": group} for source, group in sorted(provenance)]
        missing = sorted(set(cards) - playable[expansion])
        splits = {split_of(expansion, g) for g in groups}
        held = bool(families_in(cards, aliases) & withheld)
        reason = None
        if missing:
            reason = "unsupported"
            unsupported.update(missing)
        elif len(cards) < 40:
            reason = "under_40"
        elif len(splits) != 1 or expansions_by_deck[cards] > 1:
            reason = "duplicate_across_splits"
        elif "transfer" in splits and not held:
            reason = "reserved_source_without_held_family"
        if reason:
            rejected.append(
                {"deck": deck_id, "expansion": expansion, "sources": sources, "reason": reason, "unsupported": missing}
            )
            continue
        split = splits.pop()
        kept[deck_id] = {
            "expansion": expansion,
            "sources": sources,
            "cards": list(cards),
            "support": "fully_playable",
            "split": split,
        }
        by_pool[split, expansion].append(deck_id)

    rng = random.Random(seed)
    panels = {}
    for panel, n in sorted(panel_sizes.items()):
        if panel not in PANELS or n < 1:
            raise ValueError(f"invalid panel requirement {panel}: {n}")
        pairs = []
        for (split, _), pool in sorted(by_pool.items()):
            if split != panel:
                continue
            rng.shuffle(pool)
            used = set()
            distinct = []
            for deck_id in pool:
                groups = {s["group"] for s in kept[deck_id]["sources"]}
                if not used & groups:
                    used.update(groups)
                    distinct.append(deck_id)
            pairs.extend(zip(distinct[::2], distinct[1::2], strict=False))
        rng.shuffle(pairs)
        if len(pairs) < n:
            raise ValueError(f"{panel} requires {n} independent deals; found {len(pairs)}")
        panels[panel] = [
            dict(
                id=f"{panel}-{i:04d}",
                decks=[a, b],
                seed=rng.getrandbits(64),
                shuffles=[rng.getrandbits(64), rng.getrandbits(64)],
                first=rng.randrange(2),
            )
            for i, (a, b) in enumerate(pairs[:n])
        ]

    manifest = {
        "version": VERSION,
        "scope": scope,
        "seed": seed,
        "registry": catalog.revision_for(expansions),
        "held_out": sorted(withheld),
        "families": aliases,
        "decks": kept,
        "panels": panels,
        "audit": {
            "input_rows": game_rows,
            "unique_lists": len(lists),
            "rejected": rejected,
            "unsupported_lists_by_card": dict(sorted(unsupported.items())),
        },
    }
    validate(manifest, catalog)
    return manifest


def source_groups(deck):
    return {(deck["expansion"], source["group"]) for source in deck["sources"]}


def validate(manifest, catalog):
    expansions = {deck["expansion"] for deck in manifest["decks"].values()}
    expansions.update(row["expansion"] for row in manifest["audit"]["rejected"])
    if manifest["version"] != VERSION or manifest["registry"] != catalog.revision_for(expansions):
        raise ValueError("manifest version or engine card registry does not match")
    if manifest["scope"] not in ("benchmark", "fixture"):
        raise ValueError("unknown manifest scope")
    decks = manifest["decks"]
    group_splits, multisets = {}, {}
    held = set(manifest["held_out"])
    aliases = manifest["families"]
    for deck_id, deck in decks.items():
        cards = deck["cards"]
        split = deck["split"]
        groups = source_groups(deck)
        if not groups or any(not all(group) for group in groups) or any(not s["source"] for s in deck["sources"]):
            raise ValueError(f"missing source group for {deck_id}")
        if (
            len(cards) < 40
            or cards != sorted(cards)
            or set(cards) - catalog.names_for(deck["expansion"])
            or deck["support"] != "fully_playable"
        ):
            raise ValueError(f"noncanonical or unsupported deck {deck_id}")
        if split not in ("train", *PANELS) or bool(families_in(cards, aliases) & held) != (split == "transfer"):
            raise ValueError(f"held-out family or split violation in {deck_id}")
        # Exact duplicates cannot leak even when the manifest was authored outside this tool.
        key = tuple(cards)
        if key in multisets:
            raise ValueError(f"duplicate deck multiset: {deck_id} and {multisets[key]}")
        multisets[key] = deck_id
        for group in groups:
            if group_splits.setdefault(group, split) != split:
                raise ValueError(f"source draft/table crosses splits: {group}")
    for panel, deals in manifest["panels"].items():
        if panel not in PANELS or not deals:
            raise ValueError(f"unknown or empty panel {panel}")
        ids = set()
        for deal in deals:
            a, b = deal["decks"]
            seeds = [deal["seed"], *deal["shuffles"]]
            if (
                a == b
                or decks[a]["expansion"] != decks[b]["expansion"]
                or any(decks[d]["split"] != panel for d in (a, b))
                or source_groups(decks[a]) & source_groups(decks[b])
            ):
                raise ValueError(f"invalid deck pairing in {deal['id']}")
            if (
                deal["id"] in ids
                or deal["first"] not in (0, 1)
                or len(seeds) != 3
                or len(set(seeds)) != 3
                or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds)
            ):
                raise ValueError(f"invalid deal identity, seat or seeds in {deal['id']}")
            ids.add(deal["id"])


def read_manifest(path, catalog):
    manifest = json.loads(Path(path).read_text())
    validate(manifest, catalog)
    return manifest


def indexed_decks(manifest, catalog):
    return {
        deck_id: tuple(catalog.indices[deck["expansion"]][name] for name in deck["cards"])
        for deck_id, deck in manifest["decks"].items()
    }


def _training_pools(manifest, indexed, expansions):
    pools = defaultdict(list)
    for deck_id, deck in sorted(manifest["decks"].items()):
        if deck["split"] == "train":
            pools[deck["expansion"]].append(indexed[deck_id])
    if expansions is not None and (missing := [e for e in expansions if e not in pools]):
        raise ValueError(f"the manifest has no training decks for {missing}")
    return {e: pools[e] for e in (pools if expansions is None else expansions) if len(pools[e]) >= 2}


def training_pools(manifest, indexed, expansions=None):
    """Sample only retained training decks, in reproducible, within-expansion pools.

    With `expansions`, keep only those expansions, in the order given."""
    return list(_training_pools(manifest, indexed, expansions).values())


def training_expansions(manifest, indexed, expansions=None):
    """The expansions `training_pools` keeps under the same filter."""
    return list(_training_pools(manifest, indexed, expansions))


def deal_expansion(deal, decks):
    return decks[deal["decks"][0]]["expansion"]


def panel_deals(manifest, panel, expansions=None):
    """The panel's deals, restricted to `expansions` when given."""
    deals = manifest["panels"][panel]
    if expansions is None:
        return deals
    kept = [d for d in deals if deal_expansion(d, manifest["decks"]) in expansions]
    missing = sorted(set(expansions) - {deal_expansion(d, manifest["decks"]) for d in kept})
    if missing:
        raise ValueError(f"the {panel} panel has no deals for {missing}")
    return kept


def score_by_expansion(legs, deals, decks):
    """Crossed legs played over `deals`, summarized one expansion at a time."""
    of_deal = {d["id"]: deal_expansion(d, decks) for d in deals}
    out = {}
    for expansion in sorted(set(of_deal.values())):
        ids = [i for i, e in of_deal.items() if e == expansion]
        out[expansion], _ = evaluate_legs(
            [leg for leg in legs if leg["deal"] in ids],
            dependent_deals([d for d in deals if d["id"] in ids], decks),
        )
    return out


def crossed_legs(deal):
    """Cross pilot-to-deck and deck-to-play; mirrored pilots see the exact same game setup."""
    for first_deck in (deal["first"], 1 - deal["first"]):
        # Move each deck and its shuffle stream together. Spread physical first seats across deals.
        order = (0, 1) if first_deck == deal["first"] else (1, 0)
        for candidate_deck in (0, 1):
            yield {
                "deal": deal["id"],
                "decks": [deal["decks"][i] for i in order],
                "shuffles": [deal["shuffles"][i] for i in order],
                "seed": deal["seed"],
                "first": order.index(first_deck),
                "candidate_seat": order.index(candidate_deck),
            }


def leg_bounds(result, seat):
    if result in ("p0", "p1"):
        score = float(result == f"p{seat}")
        return score, score
    if result == "draw":
        return 0.5, 0.5
    if result in ("move_cap", "turn_cap", "error"):
        return 0.0, 1.0
    raise ValueError(f"unknown arena outcome: {result}")


def dependent_deals(deals, decks):
    """Connected components by shared deck or source; never bootstrap legs independently."""
    parent = list(range(len(deals)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, deal in enumerate(deals):
        for deck_id in deal["decks"]:
            for key in source_groups(decks[deck_id]):
                parent[root(i)] = root(seen.setdefault(key, i))
    components = defaultdict(list)
    for i, deal in enumerate(deals):
        components[root(i)].append(deal["id"])
    return list(components.values())


def bootstrap(bounds, components, *, seed=0, draws=2000):
    if len(components) < 2:
        return None
    import numpy as np

    totals = np.array([[(sum(bounds[d][i] for d in group)) for i in (0, 1)] for group in components])
    sizes = np.array([len(group) for group in components])
    rng = np.random.default_rng(seed)
    chosen = rng.integers(len(components), size=(draws, len(components)))
    means = totals[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)[:, None]
    return [float(np.quantile(means[:, 0], 0.025)), float(np.quantile(means[:, 1], 0.975))]


def evaluate_legs(legs, components):
    counts = dict.fromkeys(("win", "loss", "draw", "move_cap", "turn_cap", "error"), 0)
    deal_bounds = defaultdict(list)
    for leg in legs:
        result, seat = leg["result"], leg["candidate_seat"]
        lower, upper = leg_bounds(result, seat)
        label = ("win" if lower else "loss") if result in ("p0", "p1") else result
        counts[label] += 1
        deal_bounds[leg["deal"]].append((lower, upper))
    if any(len(pairs) != 4 for pairs in deal_bounds.values()) or set(deal_bounds) != {d for g in components for d in g}:
        raise ValueError("crossed results must account for four legs per deal")
    bounds = {d: tuple(sum(x) / 4 for x in zip(*pairs, strict=True)) for d, pairs in deal_bounds.items()}
    lo, hi = (sum(x) / len(legs) for x in zip(*(pair for v in deal_bounds.values() for pair in v), strict=True))
    return {
        "legs": len(legs),
        "counts": counts,
        "score": lo if lo == hi else None,
        "score_bounds": [lo, hi],
        "bootstrap_95": bootstrap(bounds, components),
        "independent_groups": len(components),
    }, bounds
