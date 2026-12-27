"""Versioned Stage 4 checkpoints, separate from drafter and pilot weights."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .deck_builder import DeckBuilder
from .deck_strength import DeckStrength
from .models import CachedCards
from .play_arena import fingerprint

VERSION = 1
MODELS = {"builder": DeckBuilder, "strength": DeckStrength}


def save(path, model, kind, cards, catalog, *, provenance):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": VERSION,
        "kind": kind,
        "cards": cards.names,
        "registry": catalog.revision,
        "card_info": fingerprint(cards.info),
        "config": model.config,
        "weights": model.state_dict(),
        "provenance": provenance,
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temp = Path(f.name)
        try:
            torch.save(payload, f)
            f.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load(path, kind, cards, catalog):
    with Path(path).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        payload = torch.load(f, map_location="cpu", weights_only=True)
    if (payload["version"], payload["kind"], payload["cards"], payload["registry"], payload["card_info"]) != (
        VERSION,
        kind,
        cards.names,
        catalog.revision,
        fingerprint(cards.info),
    ):
        raise ValueError("incompatible checkpoint kind, version or card catalog")
    model = MODELS[kind](cards, **payload["config"]) if kind == "builder" else MODELS[kind](**payload["config"])
    if kind == "builder" and "card.frozen_digest" in payload["weights"]:
        model.card = CachedCards.restore(
            payload["weights"], model.config["d"], cards.n, padded=False, names=cards.names
        )
    model.load_state_dict(payload["weights"])
    info = {
        "file": Path(path).name,
        "sha256": digest,
        "config": model.config,
        "provenance": payload["provenance"],
    }
    if kind == "builder" and "card.frozen_digest" in payload["weights"]:
        info["encoder"] = bytes(model.card.frozen_digest.tolist()).hex()
    return model.eval(), info
