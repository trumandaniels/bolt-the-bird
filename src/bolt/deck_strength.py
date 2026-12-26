"""Pilot-conditioned deck strength and decisive Premier game labels."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .data import split_of
from .play_arena import fingerprint
from .premier_data import file_digest

VERSION = 1


class DeckStrength(nn.Module):
    def __init__(self, n_cards, pilots, d=64):
        super().__init__()
        self.config = {"n_cards": n_cards, "pilots": list(pilots), "d": d}
        self.features = nn.Sequential(nn.Linear(n_cards, d, bias=False), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.weights = nn.Linear(d, len(pilots), bias=False)
        self.play_advantage = nn.Parameter(torch.zeros(len(pilots)))

    def strength(self, decks, pilot):
        scores = self.weights(self.features(decks.float() / 8))
        return scores[..., pilot]

    def forward(self, p0, p1, first, pilot):
        """Return the seat-zero win logit. Swapping seats and first player negates it."""
        scores = self.strength(torch.stack((p0, p1)), pilot)
        return scores[0] - scores[1] + (1 - 2 * first.float()) * self.play_advantage[pilot]

    def ranker(self, identity):
        pilot = self.config["pilots"].index(identity)

        @torch.inference_mode()
        def score(decks):
            return self.strength(torch.as_tensor(decks, device=self.play_advantage.device), pilot).cpu().numpy()

        return score


def _counts(ids, n):
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= n).any():
        raise ValueError("played deck contains a card outside the strength model catalog")
    return np.bincount(ids.astype(np.int64, copy=False), minlength=n)


def write_outcomes(path, cards, catalog, *, split, source, pilot, batches):
    """Persist ordered (label, completed leg) batches with both physical deck lists and starts."""
    if split not in ("train", "val"):
        raise ValueError("scorer data can only contain training or development games")
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".strength-") as tmp:
        root = Path(tmp)
        seen = set()
        shards, audit = [], Counter()
        for batch in batches:
            data = []
            for kind, leg in batch:
                key = leg["attempts"][-1]["key"]
                draft, opponent = leg["table"], leg["opponent"]
                if split_of(draft) != split or split_of(opponent) != split or draft == opponent:
                    raise ValueError("outcome uses an incompatible or non-independent source draft")
                result = leg["attempts"][-1]["result"]
                audit[result] += 1
                if result not in ("p0", "p1"):
                    continue
                # A human/model list collision or identical candidate should not upweight a game.
                if key in seen:
                    audit["duplicate"] += 1
                    continue
                job = leg["jobs"][len(leg["attempts"]) - 1]
                p0, p1 = (_counts(ids, cards.n) for ids in job[:2])
                if max(p0.max(), p1.max()) > 255 or min(p0.sum(), p1.sum()) < 40:
                    raise ValueError("invalid deck count in decisive game")
                seen.add(key)
                data.append((p0, p1, job[3], result == "p0", kind, draft, opponent, key))
            if data:
                p0, p1, first, won, kind, draft, opponent, keys = zip(*data, strict=True)
                file = f"games-{len(shards):04d}.npz"
                np.savez_compressed(
                    root / file,
                    p0=np.asarray(p0, dtype=np.uint8),
                    p1=np.asarray(p1, dtype=np.uint8),
                    first=np.asarray(first, dtype=np.uint8),
                    won=won,
                    kind=kind,
                    draft=draft,
                    opponent=opponent,
                    keys=keys,
                )
                shards.append({"file": file, "rows": len(data), "sha256": file_digest(root / file)})
        if not shards:
            raise ValueError("no decisive games for the scorer")
        manifest = {
            "version": VERSION,
            "split": split,
            "source": source,
            "pilot": pilot,
            "pilot_id": fingerprint(pilot),
            "cards": cards.names,
            "registry": catalog.revision,
            "arrays": shards,
            "outcomes": audit,
        }
        manifest["id"] = fingerprint(manifest)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(path)
    return manifest


class OutcomeData:
    def __init__(self, path, cards, catalog):
        path = Path(path)
        self.root = path if path.is_dir() else path.parent
        self.manifest = json.loads((path / "manifest.json" if path.is_dir() else path).read_text())
        ident = self.manifest.pop("id")
        if fingerprint(self.manifest) != ident:
            raise ValueError("changed outcome manifest")
        self.manifest["id"] = ident
        if (self.manifest["version"], self.manifest["cards"], self.manifest["registry"]) != (
            VERSION,
            cards.names,
            catalog.revision,
        ):
            raise ValueError("incompatible outcome version or card catalog")

    def batches(self, batch, *, rng=None):
        if batch < 1:
            raise ValueError("batch must be positive")
        shards = self.manifest["arrays"]
        for i in range(len(shards)) if rng is None else rng.permutation(len(shards)):
            shard = shards[i]
            path = self.root / shard["file"]
            if file_digest(path) != shard["sha256"]:
                raise ValueError(f"changed outcome shard: {path}")
            with np.load(path, allow_pickle=False) as data:
                columns = [data[k] for k in ("p0", "p1", "first", "won", "kind")]
            n = len(columns[0])
            order = None if rng is None else rng.permutation(n)
            for start in range(0, n, batch):
                rows = slice(start, start + batch)
                if order is not None:
                    rows = order[rows]
                yield tuple(c[rows] for c in columns)


def prediction_metrics(logits, won):
    """Calibration and discrimination on a named set of held-out decisive games."""
    z, won = np.asarray(logits, dtype=np.float64), np.asarray(won, dtype=bool)
    probs = np.exp(-np.logaddexp(0, -z))
    ascending = np.argsort(z)
    _, start, size = np.unique(z[ascending], return_index=True, return_counts=True)
    pos = int(won.sum())
    neg = len(won) - pos
    rank = np.repeat(start + (size + 1) / 2, size)
    bins = np.minimum((probs * 10).astype(int), 9)
    calibration = []
    for b in np.unique(bins):
        mask = bins == b
        calibration.append(
            {
                "bin": int(b),
                "games": int(mask.sum()),
                "predicted": float(probs[mask].mean()),
                "observed": float(won[mask].mean()),
            }
        )
    return {
        "games": len(won),
        "brier": float(np.mean((probs - won) ** 2)),
        "log_loss": float(np.logaddexp(0, np.where(won, -z, z)).mean()),
        "auc": float((rank[won[ascending]].sum() - pos * (pos + 1) / 2) / (pos * neg)) if pos and neg else None,
        "calibration": calibration,
    }
