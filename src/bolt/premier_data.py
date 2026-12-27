"""Freeze 17Lands draft histories, independent Mythic decks, and table inputs."""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import split_of
from .play_arena import fingerprint
from .sim import FOUNDATIONS, PACK, PASSING, ROUNDS, SEED_VERSION, DraftFormat, keyed_seed

SPLITS = ("train", "val", "test")
VERSION = 1
FORMAT = {"expansion": "FDN", "event_type": "PremierDraft"}
POSITIONS = PACK * ROUNDS
CHUNK = 8192
SHARD = 1024
COUNT_PREFIXES = ("pack_card_", "pool_", "deck_", "opening_hand_", "drawn_", "tutored_", "sideboard_")
DIGIT_COUNTS = re.compile(r"(?:[0-9],)*[0-9]")


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _open_csv(path):
    op = gzip.open if Path(path).suffix == ".gz" else open
    return op(path, "rt", encoding="utf-8-sig", newline="")


def _header(path):
    with _open_csv(path) as stream:
        return next(csv.reader(stream, strict=True))


def _chunks(path, header, columns, counts, limit, scope, *, count_rows=None, source_format=FORMAT):
    extra = list(source_format) if scope != "fixture" else []
    format_values = list(source_format.values()) if extra else []
    nmeta = len(columns)
    if len(header) != len(set(header)) or set(columns + counts + extra) - set(header):
        raise ValueError(f"duplicate or missing column in {path}")
    meta_idx = [header.index(key) for key in columns + extra]
    card_idx = [header.index(key) for key in counts]
    card_block = [i for i, k in enumerate(header) if k.startswith(COUNT_PREFIXES)]
    start, end = card_block[0], card_block[-1] + 1
    contiguous = end - start == len(card_block) and max(meta_idx) < start
    # The public files place all wide numeric columns between narrow metadata blocks.
    # Read the usual single-digit block as bytes; parse real CSV for quoted prefixes,
    # unusual layouts or multi-digit counts. Never use a prefix filter on rank alone.
    width, tail = 2 * (end - start) - 1, len(header) - end
    positions = np.asarray(card_idx) - start
    if positions.tolist() == list(range(end - start)):
        positions = slice(None)

    def rows(stream):
        if not contiguous:
            for row in csv.reader(stream, strict=True):
                if len(row) != len(header):
                    raise ValueError(f"wrong number of fields in {path}")
                meta = [row[i] for i in meta_idx]
                yield meta, [row[i] for i in card_idx] if count_rows is None or count_rows(meta) else None
            return
        for line in stream:
            cells = line.rstrip("\r\n").split(",", start)
            if len(cells) == start + 1 and not any('"' in cell for cell in cells[:-1]):
                meta = [cells[i] for i in meta_idx]
                if count_rows is not None and not count_rows(meta):
                    yield meta, None
                    continue
                block = cells[-1].rsplit(",", tail)[0] if tail else cells[-1]
                if len(block) == width and DIGIT_COUNTS.fullmatch(block):
                    digits = np.frombuffer(block.encode(), dtype=np.uint8)[::2]
                    yield meta, digits[positions] - ord("0")
                    continue
            row = next(csv.reader(chain((line,), stream), strict=True))
            if len(row) != len(header):
                raise ValueError(f"wrong number of fields in {path}")
            meta = [row[i] for i in meta_idx]
            yield meta, [row[i] for i in card_idx] if count_rows is None or count_rows(meta) else None

    with _open_csv(path) as stream:
        next(csv.reader(stream, strict=True))
        meta, matrix = [], np.empty((CHUNK, len(counts)), dtype=np.int16)
        for values, deck in islice(rows(stream), limit):
            if not values[0] or (extra and values[nmeta:] != format_values):
                raise ValueError(f"unexpected format or missing source draft ID in {path}")
            if deck is not None:
                matrix[len(meta)] = deck
            meta.append(values[:nmeta])
            if len(meta) == CHUNK:
                yield np.asarray(meta, dtype=object), matrix
                meta.clear()
        if meta:
            yield np.asarray(meta, dtype=object), matrix[: len(meta)]


def _groups(chunks, *count_ranges):
    """Group source-contiguous snapshot rows without per-draft DataFrame copies."""
    tail = None
    seen = set()
    for metadata, matrix in chunks:
        keys = metadata[:, 0]
        arrays = (metadata[:, 1:], *(matrix[:, s] for s in count_ranges))
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
        for i, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
            key = keys[lo]
            if key in seen:
                raise ValueError(f"noncontiguous source draft {key}")
            slices = tuple(a[lo:hi] for a in arrays)
            if i == 0 and tail is not None:
                previous, *old = tail
                if previous == key:
                    slices = tuple(np.concatenate((a, b)) for a, b in zip(old, slices, strict=True))
                else:
                    seen.add(previous)
                    yield tail
            if hi == len(keys):
                tail = (key, *(a.copy() for a in slices))
            else:
                seen.add(key)
                yield key, *slices
    if tail is not None:
        yield tail


def _shard(root, split, part, batch):
    ids, packs, picks, ranks = zip(*batch, strict=True)
    file = f"{split}-history-{part:04d}.npz"
    np.savez_compressed(root / file, ids=ids, packs=np.stack(packs), picks=np.stack(picks), ranks=np.stack(ranks))
    return {"file": file, "drafts": len(ids), "sha256": file_digest(root / file)}


def _drafts(
    path,
    root,
    cards,
    scope,
    limit,
    excluded_ids,
    *,
    layout=FOUNDATIONS,
    source_format=FORMAT,
    opening_packs=True,
    on_history=None,
):
    pack_cols = [f"pack_card_{card}" for card in cards]
    pool_cols = [f"pool_{card}" for card in cards]
    columns = ["draft_id", "draft_time", "rank", "pack_number", "pick_number", "pick"]
    header = _header(path)
    if [col for col in header if col.startswith("pack_card_")] != pack_cols:
        raise ValueError("draft CSV card order does not match the model catalog")
    chunks = _chunks(path, header, columns, pack_cols + pool_cols, limit, scope, source_format=source_format)
    idx = {card: i for i, card in enumerate(cards)}
    by_split = {part: ([], [], []) for part in SPLITS}
    drafts = defaultdict(list)
    shards = defaultdict(list)
    stats = {part: Counter() for part in SPLITS}
    first, last = None, None

    def consume(key, meta, packs, pools, layout=layout):
        nonlocal first, last
        part = split_of(key)
        metrics = stats[part]
        metrics.update(rows=len(meta), drafts=1)
        dates = [s for s in meta[:, 0] if s]
        if dates:
            first = min(first or dates[0], min(dates))
            last = max(last or dates[0], max(dates))
        if on_history is not None and part == "test":
            return
        if part == "test" and key in excluded_ids:
            metrics["prior_exposure"] += 1
            return
        if layout is None:
            width = len(meta) // ROUNDS
            if not 2 <= width <= PACK:
                metrics["incomplete_or_invalid_offer"] += 1
                return
            layout = DraftFormat(width)
        rnd, pick = meta[:, 2].astype(int), meta[:, 3].astype(int)
        size = packs.sum(1)
        valid = (rnd >= 0) & (rnd < layout.rounds) & (pick >= 0) & (pick < layout.picks)
        valid &= (size == layout.picks - pick) & (packs >= 0).all(1)
        if opening_packs:
            ids, rounds, opening = by_split[part]
            for r in range(layout.rounds):
                rows = np.flatnonzero((rnd == r) & (pick == 0))
                if len(rows) == 1 and valid[rows[0]]:
                    ids.append(key)
                    rounds.append(r)
                    opening.append(np.repeat(np.arange(1, len(cards) + 1, dtype=np.int16), packs[rows[0]]))
                    metrics["opening_packs"] += 1
        pos = rnd * layout.picks + pick
        n = layout.positions
        if len(pos) != n or not valid.all():
            metrics["incomplete_or_invalid_offer"] += 1
            return
        order = slice(None) if np.array_equal(pos, np.arange(n)) else np.argsort(pos)
        if not np.array_equal(pos[order], np.arange(n)):
            metrics["incomplete_or_invalid_offer"] += 1
            return
        chosen = np.array([idx.get(c, -1) for c in meta[order, 4]], dtype=np.int16)
        packs, pools = packs[order], pools[order]
        if (chosen < 0).any() or (packs[np.arange(n), chosen] <= 0).any():
            metrics["illegal_pick"] += 1
            return
        # Each logged pool must equal the prior pool plus exactly the prior selected copy.
        delta = np.diff(pools, axis=0)
        if (
            pools[0].any()
            or (delta < 0).any()
            or not (delta.sum(1) == 1).all()
            or not (delta[np.arange(n - 1), chosen[:-1]] == 1).all()
        ):
            metrics["pool_mismatch"] += 1
            return
        offers = np.zeros((n, layout.picks + 1), dtype=np.int16)
        rows, cols = np.nonzero(packs)
        counts = packs[rows, cols]
        rows = np.repeat(rows, counts)
        tokens = np.repeat(cols + 1, counts)
        offsets = np.searchsorted(rows, np.arange(n))
        offers[rows, np.arange(len(rows)) - offsets[rows]] = tokens
        metrics["complete"] += 1
        if on_history is not None:
            on_history(part, offers, chosen, layout)
            return
        batch = drafts[part]
        batch.append((key, offers, chosen, np.asarray(meta[order, 1], dtype="U8")))
        if len(batch) == SHARD:
            shards[part].append(_shard(root, part, len(shards[part]), batch))
            batch.clear()

    for group in _groups(chunks, slice(0, len(cards)), slice(len(cards), None)):
        consume(*group)
    for part, batch in drafts.items():
        if batch:
            shards[part].append(_shard(root, part, len(shards[part]), batch))
    return by_split, shards, stats, [first, last]


def draft_histories(path, expansion, limit):
    """Complete train/development drafts for pick experiments, without a game catalog."""
    cards = [name.removeprefix("pack_card_") for name in _header(path) if name.startswith("pack_card_")]
    rows = {"train": [], "val": []}

    def collect(part, offers, picks, layout):
        if layout.picks != PACK:
            # Keep PoolMLP's round positions. Missing picks (-1) map to padding
            # token 0, contributing neither a card to the pool nor a decision.
            positions = np.arange(layout.positions)
            aligned = positions + (positions // layout.picks) * (PACK - layout.picks)
            padded = np.zeros((POSITIONS, PACK + 1), dtype=offers.dtype)
            padded[aligned, : offers.shape[1]] = offers
            chosen = np.full(POSITIONS, -1, dtype=picks.dtype)
            chosen[aligned] = picks
            offers, picks = padded, chosen
        rows[part].append((offers, picks))

    _, _, counts, dates = _drafts(
        path,
        None,
        cards,
        "limited-prefix",
        limit,
        set(),
        layout=None,
        source_format={**FORMAT, "expansion": expansion},
        opening_packs=False,
        on_history=collect,
    )
    if not all(rows.values()):
        raise ValueError(f"{expansion}: need complete training and development drafts")
    histories = {part: tuple(map(np.stack, zip(*batch, strict=True))) for part, batch in rows.items()}
    return cards, histories, {"counts": counts, "dates": dates, "sha256": file_digest(path)}


def _field(path, cards, catalog, scope, limit, excluded_ids):
    header = _header(path)
    cols = [col for col in header if col.startswith("deck_")]
    if not set(f"deck_{card}" for card in cards) <= set(cols):
        raise ValueError("game CSV does not contain the model catalog")
    indices = {card: i for i, card in enumerate(cards) if card in catalog.supported}
    card_ids = np.array([indices.get(col[5:], -1) for col in cols])
    columns = ["draft_id", "draft_time", "rank", "match_number", "game_number", "main_colors", "splash_colors"]
    decks = {part: {} for part in SPLITS}
    fingerprints = defaultdict(set)
    colors = {}
    stats = {part: Counter() for part in SPLITS}
    counts = defaultdict(Counter)
    first, last = None, None

    def audit(part, colors, result):
        stats[part][result] += 1
        counts[part][colors, result] += 1

    drafts = {}
    initial = {}
    conflict = object()

    def color_key(main, splash):
        return (main + (f"+{splash}" if splash else "")) or "unknown"

    # Games from a single draft can be interleaved with other drafts. Retain only
    # the earliest required row's sparse deck and enough metadata to reject conflicts.
    def mythic_first(meta):
        return meta[2] == "mythic" and meta[3:5] == ["1", "1"]

    for meta, raw in _chunks(path, header, columns, cols, limit, scope, count_rows=mythic_first):
        dates = [s for s in meta[:, 1] if s]
        if dates:
            first = min(first or dates[0], min(dates))
            last = max(last or dates[0], max(dates))
        for i, (key, _, rank, match, game, main, splash) in enumerate(meta):
            if key not in drafts:
                part = split_of(key)
                drafts[key] = part, color_key(main, splash)
                stats[part]["drafts"] += 1
            stats[drafts[key][0]]["rows"] += 1
            if match != "1" or game != "1":
                continue
            if rank == "mythic":
                ix = raw[i].nonzero()[0]
                current = tuple(zip(ix.tolist(), raw[i, ix].tolist(), strict=True))
            else:
                current = None
            prev, color = initial.get(key, (current, color_key(main, splash)))
            initial[key] = (prev if prev == current else conflict), color
    for key, (part, fallback_color) in drafts.items():
        if key not in initial:
            audit(part, fallback_color, "missing_first_game")
            continue
        row, color = initial[key]
        if row is None:
            audit(part, color, "not_initial_mythic")
            continue
        if row is conflict:
            audit(part, color, "conflicting_first_game")
            continue
        if sum(n for _, n in row) < 40 or any(n < 0 or card_ids[i] < 0 for i, n in row):
            audit(part, color, "illegal_or_unsupported")
            continue
        deck = tuple(sorted(int(card_ids[i]) for i, n in row for _ in range(n)))
        fingerprints[deck].add(part)
        colors[key] = color
        if part == "test" and key in excluded_ids:
            audit(part, color, "prior_exposure")
        else:
            decks[part][key] = deck
    for part, pool in decks.items():
        for key, deck in list(pool.items()):
            if len(fingerprints[deck]) > 1:
                del pool[key]
                audit(part, colors[key], "cross_split_exact_deck")
            else:
                audit(part, colors[key], "retained")
    grouped = {
        part: {
            c: {r: n for (color, r), n in counts[part].items() if color == c}
            for c in sorted({color for color, _ in counts[part]})
        }
        for part in SPLITS
    }
    return decks, stats, grouped, [first, last]


def schedule_tables(seed, split, ids, opening_sources, field, deals, *, layout=FOUNDATIONS):
    """Freeze table inputs by ID; field selection does not consume draft RNG state."""
    if not len(opening_sources) or not field:
        raise ValueError(f"{split} needs opening packs and a legal Mythic field")
    field_ids = sorted(field)
    out = []
    for ident in ids:
        t = keyed_seed(seed, "table", split, ident)
        ix = [
            [keyed_seed(t, "opening", r, s) % len(opening_sources) for s in range(layout.seats)]
            for r in range(layout.rounds)
        ]
        out.append(
            {
                "id": ident,
                "seed": t,
                "packs": ix,
                "sources": sorted({str(opening_sources[i]) for row in ix for i in row}),
                "deals": [field_ids[keyed_seed(t, "field", i) % len(field_ids)] for i in range(deals)],
            }
        )
    return out


def independent_confirmation_tables(seed, groups, deals, opening_sources, field, *, layout=FOUNDATIONS):
    by_source = defaultdict(list)
    for i, source in enumerate(opening_sources):
        by_source[str(source)].append(i)
    # Do not treat reuse of the same source, opponent draft, or exact opponent deck as independent.
    unique_field = {}
    for key, deck in sorted(field.items()):
        unique_field.setdefault(tuple(sorted(deck)), key)
    rng = np.random.default_rng(seed)
    sources = rng.permutation(sorted(by_source.keys() - field.keys()))
    opponents = rng.permutation(list(unique_field.values()))
    width = layout.rounds * layout.seats
    if len(sources) < groups * width or len(opponents) < groups * deals:
        raise ValueError("holdout has too few disjoint opening and opponent sources for the frozen sample size")
    tables = []
    for group in range(groups):
        ident = f"confirm-{group:06d}"
        selected = sources[group * width : (group + 1) * width]
        selected_opponents = opponents[group * deals : (group + 1) * deals].tolist()
        selected_packs = [int(rng.choice(by_source[source])) for source in selected]
        tables.append(
            {
                "id": ident,
                "seed": keyed_seed(seed, ident),
                "packs": np.reshape(selected_packs, (layout.rounds, layout.seats)).tolist(),
                "sources": [*selected.tolist(), *selected_opponents],
                "deals": selected_opponents,
            }
        )
    return tables


def freeze(path, draft, games, cards, catalog, *, seed=42, tables=32, deals=4, scope="benchmark", limit=None,
           excluded_ids=()):  # fmt: skip
    if scope not in ("benchmark", "fixture", "limited-prefix") or (scope == "limited-prefix") != (limit is not None):
        raise ValueError("a row limit requires limited-prefix scope")
    if min(tables, deals) < 1 or seed < 0 or (limit is not None and limit < 1):
        raise ValueError("invalid panel size, seed or row limit")
    if list(catalog.names[: len(cards)]) != list(cards):
        raise ValueError("FDN catalog order does not match engine order")
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".freeze-") as tmp:
        root = Path(tmp)
        packs, shards, draft_stats, draft_dates = _drafts(draft, root, cards, scope, limit, set(excluded_ids))
        field, game_stats, colors, game_dates = _field(games, cards, catalog, scope, limit, set(excluded_ids))
        arrays = {}
        for part, (ids, rounds, rows) in packs.items():
            if not rows or not field[part]:
                raise ValueError(f"{part} needs opening packs and a legal Mythic field")
            lists = field[part]
            starts = np.r_[0, np.cumsum([len(deck) for deck in lists.values()])]
            opening = np.zeros((len(rows), PACK + 1), dtype=np.int16)
            opening[:, :PACK] = np.stack(rows)
            file = f"{part}.npz"
            np.savez_compressed(
                root / file,
                opening=opening,
                opening_ids=ids,
                rounds=np.asarray(rounds, dtype=np.int8),
                field_ids=list(lists),
                offsets=starts,
                decks=np.fromiter((c for deck in lists.values() for c in deck), dtype=np.int16, count=starts[-1]),
            )
            arrays[part] = {"file": file, "sha256": file_digest(root / file), "history": shards[part]}
        panel = schedule_tables(
            seed, "val", [f"val-{i:05d}" for i in range(tables)], packs["val"][0], field["val"], deals
        )
        manifest = {
            "version": VERSION,
            "scope": scope,
            "format": FORMAT,
            "row_limit": limit,
            "seed": seed,
            "seed_version": SEED_VERSION,
            "passing": list(PASSING),
            "cards": list(cards),
            "registry": catalog.revision_for({"FDN"}),
            "arrays": arrays,
            "panel": {"val": panel},
            "exposure": {
                "claim": "historical paired benchmark; prior FDN usage cannot be ruled out",
                "prior_use": "released draft/player checkpoints and local Premier smoke/selection runs used FDN",
                "excluded_test_ids": sorted(set(excluded_ids)),
                "confirmation_opened": False,
            },
            "attribution": {
                "source": "17Lands Public Data",
                "url": "https://www.17lands.com/public_datasets",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "listed_snapshot_date": "2024-12-18" if scope != "fixture" else None,
            },
            "sources": {
                label: {
                    "file": Path(p).name,
                    "sha256": file_digest(p),
                    "draft_date_range": dates,
                    "mtime_utc": datetime.fromtimestamp(Path(p).stat().st_mtime, UTC).isoformat(),
                }
                for label, p, dates in (("draft", draft, draft_dates), ("games", games, game_dates))
            },
            "counts": {"draft": draft_stats, "field": game_stats, "field_by_color": colors},
        }
        manifest["id"] = fingerprint(manifest)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(path)
    return manifest


def freeze_transfer(path, draft, oracle, expansion, layout, *, limit=None):
    """Freeze pick-only histories without needing engine support or any match outcomes."""
    from .cards import PRINTED_FEATURES

    source = {"expansion": expansion, "event_type": "PremierDraft"}
    cards = [key[10:] for key in _header(draft) if key.startswith("pack_card_")]
    printed = {row["name"]: row for row in json.loads(Path(oracle).read_text())}
    if set(cards) - printed.keys():
        raise ValueError("printed metadata does not cover the full draft catalog")
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".transfer-") as temp:
        root = Path(temp)
        _, shards, stats, dates = _drafts(
            draft, root, cards, "transfer", limit, set(), layout=layout, source_format=source, opening_packs=False
        )
        if any(not shards[split] for split in ("train", "val")):
            raise ValueError("transfer requires complete, split-safe training and development histories")
        (root / "printed.json").write_text(json.dumps([printed[name] for name in cards]))
        manifest = {
            "schema": "premier-transfer-v1",
            "scope": "pick-only" if limit is None else "limited-pick-only",
            "format": source,
            "layout": layout.metadata(),
            "features": PRINTED_FEATURES,
            "cards": cards,
            "catalog": fingerprint(cards),
            "printed": file_digest(root / "printed.json"),
            "draft_sha256": file_digest(draft),
            "draft_date_range": dates,
            "row_limit": limit,
            "arrays": {part: {"history": shards[part]} for part in SPLITS},
            "counts": stats,
        }
        manifest["id"] = fingerprint(manifest)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(path)
    return manifest


def read_transfer(path, *, splits=("train", "val")):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    from .cards import PRINTED_FEATURES

    digest = fingerprint({key: value for key, value in manifest.items() if key != "id"})
    if (
        digest != manifest["id"]
        or manifest["schema"] != "premier-transfer-v1"
        or manifest["features"] != PRINTED_FEATURES
        or manifest["catalog"] != fingerprint(manifest["cards"])
        or manifest["printed"] != file_digest(path / "printed.json")
    ):
        raise ValueError("transfer catalog or manifest changed")
    for split in splits:
        if split not in ("train", "val"):
            raise ValueError("transfer opens only training and development splits")
        for row in manifest["arrays"][split]["history"]:
            if file_digest(path / row["file"]) != row["sha256"]:
                raise ValueError(f"changed transfer history: {row['file']}")
    return FrozenPremier(path, manifest)


class FrozenPremier:
    def __init__(self, path, manifest):
        self.path = path
        self.manifest = manifest
        layout = manifest.get("layout")
        self.layout = (
            FOUNDATIONS if layout is None else DraftFormat(layout["picks"], tuple(layout["passing"]), layout["seats"])
        )
        self._pools = {}
        self._field = {}
        self._confirmation_open = False

    def confirmation_panel(self, seal, groups, deals, seed, *, output):
        """Claim the holdout before loading its archive. Only the identical run can resume."""
        claim = self.path.resolve() / ".confirmation-opened.json"
        owner = {"seal": seal, "output": str(output.resolve()), "groups": groups, "deals": deals, "seed": seed}
        try:
            with claim.open("x") as f:
                json.dump(owner, f)
        except FileExistsError:
            if json.loads(claim.read_text()) != owner:
                raise ValueError("confirmation panel was already spent on a different run") from None
        self._confirmation_open = True
        test = self.manifest["arrays"]["test"]
        if file_digest(self.path / test["file"]) != test["sha256"]:
            raise ValueError("confirmation archive changed after freezing")
        self._load("test")
        return independent_confirmation_tables(seed, groups, deals, self._pools["test"][1], self._field["test"])

    def _load(self, split):
        if split == "test" and not self._confirmation_open:
            raise ValueError("test outcomes require a sealed Premier confirmation")
        if split in self._pools:
            return
        obj = self.manifest["arrays"][split]
        with np.load(self.path / obj["file"], allow_pickle=False) as data:
            self._pools[split] = data["opening"], data["opening_ids"]
            ids, offsets, cards = data["field_ids"], data["offsets"], data["decks"]
            self._field[split] = {
                str(k): tuple(cards[a:b].tolist()) for k, a, b in zip(ids, offsets[:-1], offsets[1:], strict=True)
            }

    def packs(self, split):
        self._load(split)
        return self._pools[split][0]

    def field(self, split):
        self._load(split)
        return self._field[split]

    def panel(self, split):
        return self.manifest["panel"][split]

    def histories(self, split, batch, *, rng=None, limit=None):
        """Stream full trajectories without permuting picks within a draft."""
        if split not in ("train", "val"):
            raise ValueError("this history reader only opens training and development splits")
        shards = self.manifest["arrays"][split]["history"]
        order = range(len(shards)) if rng is None else rng.permutation(len(shards))
        for i in order:
            if limit == 0:
                break
            with np.load(self.path / shards[i]["file"], allow_pickle=False) as data:
                ids, packs, picks = (data[key] for key in ("ids", "packs", "picks"))
            count = len(ids) if limit is None else min(len(ids), limit)
            rows = slice(None) if rng is None else rng.permutation(len(ids))
            for start in range(0, count, batch):
                ix = slice(start, min(start + batch, count))
                if rng is not None:
                    ix = rows[ix]
                yield ids[ix], packs[ix], picks[ix]
            if limit is not None:
                limit -= count

    def training_tables(self, seed, ids, deals):
        self._load("train")
        return schedule_tables(
            seed, "train", ids, self._pools["train"][1], self._field["train"], deals, layout=self.layout
        )

    def development_tables(self, seed, ids, deals):
        self._load("val")
        return schedule_tables(seed, "val", ids, self._pools["val"][1], self._field["val"], deals, layout=self.layout)


def read_frozen(path, catalog, *, benchmark=False, verify_test=True):
    path = Path(path)
    if path.is_dir():
        path /= "manifest.json"
    manifest = json.loads(path.read_text())
    ident = manifest.pop("id")
    if fingerprint(manifest) != ident:
        raise ValueError("changed Premier manifest")
    manifest["id"] = ident
    if benchmark and manifest["scope"] != "benchmark":
        raise ValueError("benchmark requires a full benchmark manifest")
    fdn = catalog.revision_for({"FDN"})
    registries = {fdn, catalog.revision}
    # Version 1 initially fingerprinted the entire multi-set registry. This archived registry
    # has identical FDN card IDs and support; later-set cards are not in a Premier freeze.
    if fdn == "c361e4c22f52e62d70cde4743a5e924d7e07287adc7dc5e1f7ce3ed3ccd2a04e":
        registries.add("ba357622129fc4979b1db1d71ecd2da27f33ee4a8720406508d94ff267b05b1f")
    if (
        (manifest["version"], manifest["seed_version"], manifest["passing"]) != (VERSION, SEED_VERSION, list(PASSING))
        or manifest["registry"] not in registries
        or manifest["cards"] != list(catalog.names[: len(manifest["cards"])])
    ):
        raise ValueError("incompatible Premier manifest version, schedule or catalog")
    for split, item in manifest["arrays"].items():
        if split == "test" and not verify_test:
            continue
        for arr in (item, *item["history"]):
            file = path.parent / arr["file"]
            if file_digest(file) != arr["sha256"]:
                raise ValueError(f"changed Premier array: {file}")
    return FrozenPremier(path.parent, manifest)
