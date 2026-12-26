"""Independent pool-to-deck model and a quantity-constrained Limited decoder."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cards import COLORS
from .deckbuild import DECK


def basic_ids(cards):
    return [cards.basic_id[c] for c in COLORS]


def legal_rows(decks, pools, cards, *, allowed=None):
    """Legal deck rows: exact size, integer counts, and pool-bounded nonbasic copies."""
    cap = pools.copy()
    cap[:, basic_ids(cards)] = DECK
    if allowed is not None:
        cap[:, ~allowed] = 0
    return ((decks >= 0) & (decks <= cap) & (decks == np.floor(decks))).all(1) & (decks.sum(1) == DECK)


def _pool_rows(pools, cards):
    pools = np.asarray(pools)
    if (
        pools.ndim != 2
        or pools.shape[1] != cards.n
        or pools.dtype.kind not in "iuf"
        or not ((pools >= 0) & (pools <= DECK + 2) & (pools == np.floor(pools))).all()
    ):
        raise ValueError("expected nonnegative integer pool counts in catalog order")
    return pools


def _allowed(allowed, cards):
    if allowed is None:
        return None
    allowed = np.asarray(allowed, dtype=bool)
    if allowed.shape != (cards.n,) or not allowed[basic_ids(cards)].all():
        raise ValueError("playable mask must match the catalog and allow normal basics")
    return allowed


def legal_deck(deck, pool, cards, *, allowed=None):
    deck = np.asarray(deck)
    if deck.shape != (cards.n,) or deck.dtype.kind not in "iuf":
        return False
    return bool(
        legal_rows(deck[None], _pool_rows(np.asarray(pool)[None], cards), cards, allowed=_allowed(allowed, cards))[0]
    )


def _ordinal(raw):
    # P(keep >= k) decreases with k. A monotone log-odds sequence also gives
    # the exact marginal gains for the decoder's ordinal Bernoulli objective.
    first = raw[..., :1]
    return torch.cat((first, first - F.softplus(raw[..., 1:]).cumsum(-1)), dim=-1)


class DeckBuilder(nn.Module):
    def __init__(self, cards, d=64, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.cards = cards
        self.config = dict(d=d, layers=layers, heads=heads, dropout=dropout)
        self.card = nn.Embedding(cards.n, d)
        self.count = nn.Embedding(DECK + 3, d)
        self.summary = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.keep = nn.Linear(d, DECK)
        self.basics = nn.Linear(d, len(COLORS) * DECK)
        self.lands = nn.Linear(d, DECK + 1)
        normal = basic_ids(cards)
        self.normal = np.zeros(cards.n, dtype=bool)
        self.normal[normal] = True
        self.register_buffer("basic_cols", torch.tensor(normal), persistent=False)
        self.register_buffer("land_mask", torch.tensor(cards.land), persistent=False)
        self.register_buffer("steps", torch.arange(1, DECK + 1), persistent=False)

    def forward(self, pools):
        # Pack only present cards. With no positional encoding, ordering within the set is immaterial.
        present = pools > 0
        row, col = present.nonzero(as_tuple=True)
        sizes = present.sum(1)
        width = int(sizes.max())
        starts = sizes.cumsum(0) - sizes
        position = torch.arange(len(row), device=pools.device) - starts[row]
        ids = torch.zeros((len(pools), width), dtype=torch.long, device=pools.device)
        counts = torch.zeros_like(ids)
        ids[row, position] = col
        counts[row, position] = pools[row, col]
        tokens = self.card(ids) + self.count(counts)
        tokens = torch.cat((self.summary.expand(len(pools), 1, -1), tokens), dim=1)
        pad = F.pad(counts == 0, (1, 0), value=False)
        states = self.encoder(tokens, src_key_padding_mask=pad)
        return (
            ids,
            counts,
            _ordinal(self.keep(states[:, 1:])),
            _ordinal(self.basics(states[:, 0]).reshape(-1, len(COLORS), DECK)),
            self.lands(states[:, 0]),
        )

    def loss(self, pools, decks):
        pools = torch.as_tensor(pools, dtype=torch.long, device=self.summary.device)
        decks = torch.as_tensor(decks, dtype=torch.long, device=self.summary.device)
        ids, counts, keep, basics, lands = self(pools)
        copies = decks.gather(1, ids)
        mask = (self.steps <= counts[..., None]) & ~torch.isin(ids, self.basic_cols)[..., None]
        loss = F.binary_cross_entropy_with_logits(keep, (copies[..., None] >= self.steps).float(), reduction="none")
        basic_loss = F.binary_cross_entropy_with_logits(
            basics, (decks[:, self.basic_cols, None] >= self.steps).float(), reduction="sum"
        ) / (len(pools) * DECK)
        return (
            loss.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)
            + basic_loss
            + F.cross_entropy(lands, decks[:, self.land_mask].sum(1))
        )

    def _capacity(self, pool, allowed):
        cap = np.minimum(pool, DECK).astype(np.int64)
        cap[self.normal] = DECK
        if allowed is not None:
            cap[~allowed] = 0
        return cap

    def _predictions(self, pools):
        return [t.cpu().numpy() for t in self(torch.as_tensor(pools, dtype=torch.long, device=self.summary.device))]

    def _decodes(self, cap, ids, counts, keep, basics, land_scores, *, random=None):
        cols = np.concatenate((ids[counts > 0], basic_ids(self.cards)))
        nonbasic = ~self.normal[ids[counts > 0]]
        cols = cols[np.r_[nonbasic, np.ones(len(COLORS), dtype=bool)]]
        logits = np.concatenate((keep[counts > 0][nonbasic], basics))
        if random is not None:
            logits += random.gumbel(size=(len(cols), 1))
            land_scores = land_scores + random.gumbel(size=DECK + 1)
        copies = cap[cols]
        card = np.repeat(cols, copies)
        gain = logits[np.arange(DECK) < copies[:, None]]
        is_land = self.cards.land[card]

        def best(land):
            ix = np.flatnonzero(is_land == land)
            ix = ix[np.argsort(-gain[ix], kind="stable")[:DECK]]
            return card[ix], np.r_[0.0, np.cumsum(gain[ix], dtype=np.float64)]

        spells, spell_score = best(False)
        lands, land_score = best(True)
        # At a fixed land count, select the best marginal gains in both groups. Ties
        # keep earlier copies first; each chosen prefix is therefore a legal quantity.
        n = np.arange(DECK - len(spells), len(lands) + 1)
        score = land_scores[n] + land_score[n] + spell_score[DECK - n]
        for k in n[np.argsort(-score, kind="stable")]:
            yield np.bincount(np.r_[spells[: DECK - k], lands[:k]], minlength=self.cards.n).astype(np.uint8)

    @torch.inference_mode()
    def build(self, pools, *, allowed=None):
        pools = _pool_rows(pools, self.cards)
        allowed = _allowed(allowed, self.cards)
        if not len(pools):
            return np.empty((0, self.cards.n), dtype=np.uint8)
        output = self._predictions(pools)
        return np.stack(
            [
                next(self._decodes(self._capacity(p, allowed), *args))
                for p, args in zip(pools, zip(*output, strict=True), strict=True)
            ]
        )

    @torch.inference_mode()
    def candidates(self, pool, *, incumbent=None, allowed=None, scorer=None, seed=0, steps=1):
        """Propose at most four unique lists; keep control and exploration unrefined."""
        if steps < 0:
            raise ValueError("refinement steps must be nonnegative")
        pools = _pool_rows(np.asarray(pool)[None], self.cards)
        allowed = _allowed(allowed, self.cards)
        result, used = {}, set()

        def add(label, decks):
            for deck in decks:
                key = deck.tobytes()
                if key not in used:
                    used.add(key)
                    result[label] = deck
                    break

        cap = self._capacity(pools[0], allowed)
        args = [t[0] for t in self._predictions(pools)]
        proposals = self._decodes(cap, *args)
        primary = next(proposals)
        if incumbent is not None:
            if not legal_deck(incumbent, pools[0], self.cards, allowed=allowed):
                raise ValueError("illegal incumbent deck")
            if not np.array_equal(primary, incumbent):
                add("learned", (primary,))
            add("incumbent", (np.asarray(incumbent, dtype=np.uint8),))
        else:
            add("learned", (primary,))
        add("alternative", proposals)
        rng = np.random.default_rng(seed)
        add("exploration", (d for _ in range(4) for d in self._decodes(cap, *args, random=rng)))
        if "exploration" not in result:
            # Even saturated logits must not eliminate the exploration arm.
            add("exploration", _random_swaps(primary, cap, rng))
        if incumbent is None:
            add("extra", proposals)
        if scorer is not None and steps:
            for label in ("learned", "alternative", "extra"):
                if label in result:
                    deck = result[label]
                    used.remove(deck.tobytes())
                    result[label] = _refine(deck, cap, scorer, used, steps)
                    used.add(result[label].tobytes())
        return result


def candidate_scores(scorer, decks):
    scores = np.asarray(scorer(decks), dtype=float)
    if scores.shape != (len(decks),) or not np.isfinite(scores).all():
        raise ValueError("scorer must return one finite score per deck")
    return scores


def _swaps(deck, cap):
    remove, insert = np.flatnonzero(deck), np.flatnonzero(deck < cap)
    drop, add = np.repeat(remove, len(insert)), np.tile(insert, len(remove))
    mask = drop != add
    return drop[mask], add[mask]


def _random_swaps(deck, cap, rng):
    drop, add = _swaps(deck, cap)
    for i in rng.permutation(len(drop)):
        trial = deck.copy()
        trial[drop[i]] -= 1
        trial[add[i]] += 1
        yield trial


def _refine(deck, cap, scorer, used, steps):
    for _ in range(steps):
        drop, add = _swaps(deck, cap)
        trials = np.repeat(deck[None], 1 + len(drop), axis=0)
        rows = np.arange(1, len(trials))
        trials[rows, drop] -= 1
        trials[rows, add] += 1
        scores = candidate_scores(scorer, trials)
        for i in np.argsort(-scores, kind="stable"):
            if not i or trials[i].tobytes() not in used:
                break
        if not i:
            break
        deck = trials[i].copy()
    return deck
