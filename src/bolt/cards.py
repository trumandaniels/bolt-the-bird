"""Card facts the simulator and deck builder need: colors, rarity, which cards are basic lands."""

import hashlib
import json
import re
from itertools import combinations

import numpy as np

from .data import ASSETS

COLORS = "WUBRG"
BASIC_OF = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
PAIRS = ["".join(p) for p in combinations(COLORS, 2)]
PRINTED_TYPES = ("Artifact", "Battle", "Creature", "Enchantment", "Instant", "Land", "Planeswalker", "Sorcery")
KEYWORDS = ("deathtouch", "defender", "double strike", "first strike", "flash", "flying", "haste",
            "hexproof", "indestructible", "lifelink", "menace", "reach", "trample", "vigilance", "ward")  # fmt: skip
SET_MECHANICS = ("cycling", "convoke", "delve", "disguise", "earthbend", "exhaust", "harmonize", "kicker",
                 "landfall", "mobilize", "offspring", "prowess", "saddle", "station", "surveil", "unearth",
                 "warp")  # fmt: skip
PRINTED_FEATURES = "printed-v2"
TEXT_FEATURES = "oracle-hash-v1"


def rules_features(names, oracle, width=128):
    """A separate, fixed-width bag of Oracle tokens with no train- or target-fitted vocabulary."""
    by_name = {card["name"]: card for card in oracle}
    vectors = np.zeros((len(names), width), dtype=np.float32)
    for i, name in enumerate(names):
        prose = (by_name[name].get("oracle_text") or "").lower().replace(name.lower(), " card ")
        for token in re.findall(r"[a-z]+|[0-9]+", prose):
            key = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
            vectors[i, key % width] += 1 if key & 0x80000000 else -1
        norm = np.linalg.norm(vectors[i])
        if norm:
            vectors[i] /= norm
    return vectors


def printed_features(cards, oracle):
    """Fixed schema, independent of card frequency, set position, draft, pool, and Oracle prose."""
    by_name = {card["name"]: card for card in oracle}

    def small_number(text):
        return (float(text) / 10, 0.0) if str(text).isdigit() else (0.0, 1.0)

    rows = []
    for card in cards.info:
        label = card["name"]
        if label not in by_name:
            raise ValueError(f"missing printed features for {label}")
        printed = by_name[label]
        mana = re.findall(r"\{([^}]+)\}", printed.get("mana_cost") or "")
        mana_value = float(printed["cmc"])
        kind = re.split(r"\s+[—-]\s+", printed["type_line"])[0].split()
        keywords = {word.lower() for word in printed.get("keywords", [])}
        rows.append([
            *(color in card["color"] for color in COLORS),
            *(sum(color in symbol.split("/") for symbol in mana) / 4 for color in COLORS),
            mana_value / 10,
            sum(symbol.isdigit() for symbol in mana) / 4,
            "X" in mana,
            any("/" in symbol for symbol in mana),
            *small_number(printed.get("power")),
            *small_number(printed.get("toughness")),
            *(name in kind for name in PRINTED_TYPES),
            *(printed["rarity"] == rarity for rarity in ("common", "uncommon", "rare", "mythic", "basic")),
            *(word in keywords for word in (*KEYWORDS, *SET_MECHANICS)),
        ])  # fmt: skip
    return np.asarray(rows, dtype=np.float32)


class CardInfo:
    def __init__(self, set_code: str = "FDN", info: list[dict] | None = None):
        """Loads assets/<set>_card_info.json, or takes `info` directly (tests)."""
        self.info = info if info is not None else json.loads((ASSETS / f"{set_code}_card_info.json").read_text())
        self.names = [c["name"] for c in self.info]
        self.n = len(self.info)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.colors = np.zeros((self.n, 5), bool)
        for i, c in enumerate(self.info):
            for ch in c["color"]:
                self.colors[i, COLORS.index(ch)] = True
        self.basic = np.array([c["rarity"] == "basic" for c in self.info])
        self.rare = np.array([c["rarity"] in ("rare", "mythic") for c in self.info])
        self.land = np.array(["Land" in " ".join(c["types"]) for c in self.info])
        self.basic_id = {col: self.index[name] for col, name in BASIC_OF.items()}

    def castable_in(self, pair: str) -> np.ndarray:
        """(n_cards,) spells a deck in these two colors can play: on-color or colorless. No lands."""
        allowed = np.zeros(5, bool)
        for ch in pair:
            allowed[COLORS.index(ch)] = True
        return ~self.land & ~(self.colors & ~allowed).any(1)

    def fixers_for(self, pair: str) -> np.ndarray:
        """(n_cards,) nonbasic lands that make this pair's colors: its dual lands, plus any-color
        lands like Evolving Wilds. Colorless utility lands are left out."""
        out = np.zeros(self.n, bool)
        for i, c in enumerate(self.info):
            makes = c.get("produces", "")
            if self.land[i] and not self.basic[i] and makes and (set(makes) <= set(pair) or len(makes) == 5):
                out[i] = True
        return out
