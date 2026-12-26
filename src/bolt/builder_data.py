"""Join complete Premier draft histories to initial 40-card human lists."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .cards import COLORS
from .data import split_of
from .play_arena import fingerprint
from .premier_data import POSITIONS, SHARD, SPLITS, _chunks, _header, file_digest

VERSION = 1


def _complete_picks(frozen):
    pools = {}
    for split in SPLITS:
        for shard in frozen.manifest["arrays"][split]["history"]:
            with np.load(frozen.path / shard["file"], allow_pickle=False) as data:
                for key, picks in zip(data["ids"].tolist(), data["picks"], strict=True):
                    if split_of(key) != split or key in pools:
                        raise ValueError(f"duplicate or misplaced history: {key}")
                    if (
                        picks.shape != (POSITIONS,)
                        or (picks < 0).any()
                        or (picks >= len(frozen.manifest["cards"])).any()
                    ):
                        raise ValueError(f"invalid complete history: {key}")
                    pools[key] = picks
    return pools


def _initial_decks(games, frozen, pools, cards, catalog):
    header = _header(games)
    columns = [c for c in header if c.startswith("deck_")]
    if not set(f"deck_{c}" for c in cards.names) <= set(columns):
        raise ValueError("game CSV does not contain the builder card catalog")
    indices = np.array([cards.index.get(c[5:], -1) if c[5:] in catalog.supported else -1 for c in columns])
    meta = ["draft_id", "rank", "match_number", "game_number"]
    source = frozen.manifest

    def eligible(row):
        return row[2:4] == ["1", "1"] and row[0] in pools

    initial, conflicts = {}, set()
    for rows, counts in _chunks(
        games, header, meta, columns, source["row_limit"], source["scope"], count_rows=eligible
    ):
        for i, (key, rank, match, game) in enumerate(rows):
            if match != "1" or game != "1" or key not in pools or key in conflicts:
                continue
            ix = counts[i].nonzero()[0]
            row = (rank, tuple(zip(ix.tolist(), counts[i, ix].tolist(), strict=True)))
            if initial.setdefault(key, row) != row:
                conflicts.add(key)
    return initial, conflicts, indices


def freeze_builder(path, frozen, games, cards, catalog):
    """Build a separate dataset without changing the frozen opponent field or source splits."""
    source = frozen.manifest
    if source["cards"] != cards.names or source["registry"] != catalog.revision:
        raise ValueError("builder and frozen Premier catalogs differ")
    if (digest := file_digest(games)) != source["sources"]["games"]["sha256"]:
        raise ValueError("raw games do not match the frozen Premier snapshot")
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    pools = _complete_picks(frozen)
    initial, conflicts, indices = _initial_decks(games, frozen, pools, cards, catalog)
    bounded = np.ones(cards.n, dtype=bool)
    bounded[[cards.basic_id[c] for c in COLORS]] = False
    stats = {split: Counter() for split in SPLITS}
    retained = {split: [] for split in SPLITS}
    deck_splits = {}
    for key, picks in pools.items():
        split = split_of(key)
        stats[split]["complete"] += 1
        if key in conflicts:
            stats[split]["conflicting_first_game"] += 1
        elif key not in initial:
            stats[split]["missing_first_game"] += 1
        else:
            rank, row = initial[key]
            if any(n < 0 or indices[i] < 0 for i, n in row):
                stats[split]["illegal_or_unsupported"] += 1
                continue
            if sum(n for _, n in row) != 40:
                stats[split]["not_40_cards"] += 1
                continue
            pool = np.bincount(picks, minlength=cards.n).astype(np.uint8)
            deck = np.zeros(cards.n, dtype=np.uint8)
            for i, n in row:
                deck[indices[i]] = n
            if (deck[bounded] > pool[bounded]).any():
                stats[split]["pool_mismatch"] += 1
                continue
            signature = deck.tobytes()
            previous = deck_splits.setdefault(signature, split)
            if previous != split:
                deck_splits[signature] = None
            retained[split].append((key, rank, pool, signature))
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".builder-") as tmp:
        root = Path(tmp)
        arrays = {split: [] for split in SPLITS}
        ranks = {split: Counter() for split in SPLITS}
        for split, rows in retained.items():
            kept = [(k, r, p, d) for k, r, p, d in rows if deck_splits[d] == split]
            stats[split].update(cross_split_exact_deck=len(rows) - len(kept), retained=len(kept))
            for start in range(0, len(kept), SHARD):
                ids, rank, pool, decks = zip(*kept[start : start + SHARD], strict=True)
                ranks[split].update(rank)
                file = f"{split}-{start // SHARD:04d}.npz"
                np.savez_compressed(
                    root / file,
                    ids=ids,
                    ranks=rank,
                    pools=np.stack(pool),
                    decks=np.frombuffer(b"".join(decks), dtype=np.uint8).reshape(-1, cards.n),
                )
                arrays[split].append({"file": file, "rows": len(ids), "sha256": file_digest(root / file)})
        manifest = {
            "version": VERSION,
            "scope": source["scope"],
            "row_limit": source["row_limit"],
            "premier": source["id"],
            "games_sha256": digest,
            "cards": cards.names,
            "registry": catalog.revision,
            "attribution": source["attribution"],
            "arrays": arrays,
            "counts": stats,
            "ranks": ranks,
        }
        manifest["id"] = fingerprint(manifest)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(path)
    return manifest


class BuilderData:
    def __init__(self, root, manifest):
        self.root = root
        self.manifest = manifest

    def batches(self, split, batch, *, rng=None, limit=None, with_ids=False):
        """Read one shard at a time. Train shuffles shards and their rows, never source splits."""
        if batch < 1 or (limit is not None and limit < 1):
            raise ValueError("batch and row limit must be positive")
        shards = self.manifest["arrays"][split]
        for i in range(len(shards)) if rng is None else rng.permutation(len(shards)):
            if limit == 0:
                break
            shard = shards[i]
            path = self.root / shard["file"]
            if file_digest(path) != shard["sha256"]:
                raise ValueError(f"changed builder shard: {path}")
            with np.load(path, allow_pickle=False) as data:
                pool, deck = data["pools"], data["decks"]
                ids = data["ids"] if with_ids else None
            count = len(pool) if limit is None else min(len(pool), limit)
            order = None if rng is None else rng.permutation(len(pool))
            for start in range(0, count, batch):
                rows = slice(start, min(start + batch, count))
                if order is not None:
                    rows = order[rows]
                yield (pool[rows], deck[rows]) if ids is None else (ids[rows], pool[rows], deck[rows])
            if limit is not None:
                limit -= count


def read_builder(path, cards, catalog):
    path = Path(path)
    path = path / "manifest.json" if path.is_dir() else path
    manifest = json.loads(path.read_text())
    ident = manifest.pop("id")
    if fingerprint(manifest) != ident:
        raise ValueError("changed builder manifest")
    if (manifest["version"], manifest["cards"], manifest["registry"]) != (VERSION, cards.names, catalog.revision):
        raise ValueError("incompatible builder version or card catalog")
    manifest["id"] = ident
    return BuilderData(path.parent, manifest)
