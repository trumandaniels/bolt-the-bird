"""Draft models. Both take (pool, pack, pack_number, pick_number) and return a logit per card in
the vocabulary; cards not in the pack are masked to -inf.

Card ids are stored +1 so 0 can mean "empty slot".
"""

import hashlib
import json
import re
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .sim import PACK, PASSING, ROUNDS

N_POS = ROUNDS * PACK


def catalog_digest(names):
    return hashlib.sha256(json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode()).digest()


def encoding_digest(vectors, catalog):
    values = vectors.detach().cpu().contiguous()
    h = hashlib.sha256(b"bolt-frozen-card-v1" + catalog)
    h.update(str(tuple(values.shape)).encode())
    h.update(memoryview(values.numpy()).cast("B"))
    return h.digest()


class CachedCards(nn.Module):
    """Standalone frozen catalog vectors, with an optional trainable task-specific projection."""

    def __init__(self, vectors, catalog, output, padded):
        super().__init__()
        if vectors.ndim != 2 or vectors.dtype != torch.float32 or not torch.isfinite(vectors).all():
            raise ValueError("expected finite FP32 catalog vectors")
        self.embedding_dim = output
        self.register_buffer("weight", F.pad(vectors, (0, 0, 1, 0)) if padded else vectors.clone())
        self.register_buffer("frozen_catalog", torch.tensor(list(catalog), dtype=torch.uint8))
        self.register_buffer("frozen_digest", torch.tensor(list(encoding_digest(vectors, catalog)), dtype=torch.uint8))
        self.projection = (
            nn.Linear(vectors.shape[1], output, bias=False) if vectors.shape[1] != output else nn.Identity()
        )

    def forward(self, ids):
        return self.projection(F.embedding(ids, self.weight))

    @classmethod
    def restore(cls, state, output, n_cards, *, padded, names=None):
        vectors = state["card.weight"]
        offset = int(padded)
        catalog = bytes(state["card.frozen_catalog"].tolist())
        digest = bytes(state["card.frozen_digest"].tolist())
        if (
            len(vectors) != n_cards + offset
            or (names is not None and catalog != catalog_digest(names))
            or (padded and vectors[0].any())
            or digest != encoding_digest(vectors[offset:], catalog)
        ):
            raise ValueError("frozen card encoder digest or catalog mismatch")
        return cls(vectors[offset:], catalog, output, padded)


def use_card_vectors(model, artifact, names, *, padded):
    vectors = artifact["vectors"]
    catalog = catalog_digest(names)
    if (
        artifact["version"] != 1
        or artifact["names"] != names
        or len(vectors) != len(names)
        or artifact["digest"] != encoding_digest(vectors, catalog).hex()
    ):
        raise ValueError("frozen card encoder digest or catalog mismatch")
    model.card = CachedCards(vectors, catalog, model.card.embedding_dim, padded).to(model.card.weight.device)


def fit_card_vectors(printed, labels, *, shared, steps, seed, width=64):
    """Fit on aggregated train-only choice/keep counts, with the same features and task losses."""
    printed = torch.as_tensor(printed)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    if printed.ndim != 2 or labels.shape != (2, 2, len(printed)) or not (labels[:, 0] > 0).any(-1).all():
        raise ValueError("need train exposures for both encoding tasks")
    exposure, targets = labels.unbind(1)
    if (targets < 0).any() or (targets > exposure).any():
        raise ValueError("encoder labels must count successes within exposures")

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.id = nn.Parameter(torch.zeros((len(printed), width)))
            self.features = nn.Sequential(nn.Linear(printed.shape[1], width), nn.GELU(), nn.Linear(width, width))
            self.norm = nn.LayerNorm(width)

        def forward(self):
            return self.norm(self.features(printed) + self.id)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        first = Encoder()
        second = first if shared else Encoder()
        if not shared:
            second.load_state_dict(first.state_dict())
        readout = nn.ModuleList(nn.Linear(width, 1) for _ in range(2))
    parameters = [*first.parameters(), *(() if shared else second.parameters()), *readout.parameters()]
    opt = torch.optim.Adam(parameters, lr=0.01)
    for _ in range(steps):
        a = first()
        b = a if shared else second()
        scores = torch.stack((readout[0](a).squeeze(-1), readout[1](b).squeeze(-1)))
        loss = ((F.softplus(scores) * exposure - scores * targets).sum(-1) / exposure.sum(-1)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        a = first().contiguous()
        return a, a if shared else second().contiguous()


def to_vocab(token_logits: torch.Tensor, pack: torch.Tensor, n_cards: int) -> torch.Tensor:
    """Scatter per-slot logits onto the card vocabulary; everything not in the pack is -inf."""
    out = torch.full((pack.shape[0], n_cards + 1), float("-inf"), device=pack.device)
    out = out.scatter_reduce(1, pack.long(), token_logits.float().masked_fill(pack == 0, float("-inf")), "amax")
    return out[:, 1:]


class PoolMLP(nn.Module):
    """Baseline: sum the pool's card embeddings, run an MLP, and dot the result with each pack card.
    Knows what you've taken, but not how the cards relate to each other."""

    def __init__(self, n_cards: int, d: int = 128):
        super().__init__()
        self.n_cards = n_cards
        self.pool_emb = nn.Embedding(n_cards + 1, d, padding_idx=0)
        self.card_emb = nn.Embedding(n_cards + 1, d, padding_idx=0)
        self.card_bias = nn.Embedding(n_cards + 1, 1, padding_idx=0)
        self.pos = nn.Embedding(N_POS, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def embeddings(self):
        return self.pool_emb.weight, self.card_emb.weight, self.card_bias.weight

    def forward(self, pool, pack, pack_number, pick_number):
        pool_w, card_w, bias = self.embeddings()
        pos = pack_number.long() * 14 + pick_number.long()
        h = self.mlp(nn.functional.embedding(pool.long(), pool_w, padding_idx=0).sum(1) / 8 + self.pos(pos))
        c = nn.functional.embedding(pack.long(), card_w, padding_idx=0)
        logits = (c * h[:, None]).sum(-1) + nn.functional.embedding(pack.long(), bias, padding_idx=0).squeeze(-1)
        return to_vocab(logits, pack, self.n_cards)

    def history_logits(self, packs, picks):
        """One score per distinct offer in sorted Premier histories; only earlier picks form the pool."""
        pool_w, card_w, bias = self.embeddings()
        previous = nn.functional.embedding(picks[:, :-1] + 1, pool_w, padding_idx=0).cumsum(1)
        h = self.mlp(nn.functional.pad(previous, (0, 0, 1, 0)) / 8 + self.pos.weight)
        scores = (card_w[packs] * h.unsqueeze(2)).sum(-1) + bias[packs].squeeze(-1)
        mask = packs == 0
        mask[:, :, 1:] |= packs[:, :, 1:] == packs[:, :, :-1]
        return scores.masked_fill(mask, -torch.inf)


def oracle_features(cards):
    """Set-independent public card facts. No names, set IDs, pick or game statistics."""
    rows = []
    for card in cards:
        cost = card["mana_cost"] or ""
        colors = card["colors"] or []
        text = (card["oracle_text"] or "").lower().replace(card["name"].lower(), "~")
        types = card["type_line"].split(" — ")[0].split()
        # Noncreatures have either absent or null combat stats across Oracle snapshots.
        stats = [str(card.get(k)) for k in ("power", "toughness")]
        rows.append(
            [
                1,
                card["cmc"] / 5,
                len(colors) / 2,
                len(text) / 200,
                *(float(x) / 5 if x.isdecimal() else 0 for x in stats),
                *(2 * (c in colors) for c in "WUBRG"),
                *(cost.count(c) for c in "WUBRG"),
                *(f"{{{c}}}" in text for c in "WUBRG"),
                *(card["rarity"] == r for r in ("common", "uncommon", "rare", "mythic")),
                *(
                    t in types
                    for t in (
                        "Land",
                        "Basic",
                        "Creature",
                        "Artifact",
                        "Enchantment",
                        "Instant",
                        "Sorcery",
                        "Planeswalker",
                        "Legendary",
                    )
                ),
                *(
                    word in text
                    for word in (
                        "flying",
                        "haste",
                        "trample",
                        "lifelink",
                        "vigilance",
                        "deathtouch",
                        "first strike",
                        "menace",
                        "destroy",
                        "exile",
                        "target creature",
                        "damage",
                        "draw",
                        "counter",
                        "token",
                        "graveyard",
                        "enters",
                        "discard",
                        "search",
                        "add ",
                        "any color",
                        "sacrifice",
                        "return",
                        "equip",
                        "tap ",
                    )
                ),
                bool(re.search(r"[+-]\d+/[+-]\d+", text)),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


class OraclePoolMLP(PoolMLP):
    """Share projections across sets; learn a separate residual for each local card ID."""

    def __init__(self, features, d=32):
        super().__init__(len(features), d)
        self.register_buffer("features", features)
        self.projection = nn.Linear(features.shape[1], 2 * d + 1, bias=False)
        for embedding in (self.pool_emb, self.card_emb, self.card_bias):
            nn.init.zeros_(embedding.weight)

    def adapt(self, features):
        target = OraclePoolMLP(features, self.pos.embedding_dim)
        target.projection = deepcopy(self.projection)
        target.pos = deepcopy(self.pos)
        target.mlp = deepcopy(self.mlp)
        return target

    def embeddings(self):
        d = self.pos.embedding_dim
        shared = self.projection(self.features).split((d, d, 1), dim=1)
        local = (self.pool_emb, self.card_emb, self.card_bias)
        return tuple(e.weight + nn.functional.pad(s, (0, 0, 1, 0)) for e, s in zip(local, shared, strict=True))

    @torch.no_grad()
    def as_pool_mlp(self):
        """Fold the projections into ordinary PoolMLP weights for simulation."""
        out = PoolMLP(self.n_cards, self.pos.embedding_dim)
        out.pos.load_state_dict(self.pos.state_dict())
        out.mlp.load_state_dict(self.mlp.state_dict())
        for emb, weights in zip((out.pool_emb, out.card_emb, out.card_bias), self.embeddings(), strict=True):
            emb.weight.copy_(weights)
        return out


class TransferCards(nn.Module):
    """Printed features project directly for unseen cards; ID corrections start at zero."""

    def __init__(self, features, known, d, mode):
        super().__init__()
        self.embedding_dim = d
        self.mode = mode
        self.register_buffer("printed", F.pad(torch.as_tensor(features), (0, 0, 1, 0)))
        self.register_buffer("known", F.pad(torch.as_tensor(known, dtype=torch.bool), (1, 0)))
        self.projection = nn.Linear(self.printed.shape[-1], d, bias=False) if mode != "ids" else None
        self.identities = nn.Embedding(len(self.printed), d, padding_idx=0)
        nn.init.zeros_(self.identities.weight)
        self.use_correction = mode == "ids"

    def forward(self, ids):
        encoded = self.projection(self.printed[ids]) if self.projection is not None else None
        if self.use_correction:
            i = ids if self.training else ids.masked_fill(~self.known[ids], 0)
            correction = self.identities(i)
            return correction if encoded is None else encoded + correction
        return encoded

    def adapt(self, target_ids):
        self.use_correction = True
        self.known[target_ids] = True


class DraftTransformer(nn.Module):
    """Main model: one token per card in the pool and the pack, plus a draft-position token.
    Self-attention lets every pack card look at every pool card ("does this fit what I have?")
    and at the rest of the pack ("what will I lose by passing this?"). No sequence positions:
    a pool is a set."""

    def __init__(
        self, n_cards: int, d: int = 192, layers: int = 4, heads: int = 6, dropout: float = 0.1,
        *, position_stride=PACK, rounds=ROUNDS,
    ):  # fmt: skip
        super().__init__()
        self.n_cards = n_cards
        self.card = nn.Embedding(n_cards + 1, d, padding_idx=0)
        self.kind = nn.Embedding(3, d)  # 0 position token, 1 pool card, 2 pack card
        self.position_stride = position_stride
        self.pos = nn.Embedding(position_stride * rounds, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        self.residual = None
        self.history = None
        self.history_mode = None

    def configure_history(self, mode, width=128):
        """Add prefix memory, or the same parameter budget using just the visible current state."""
        self.history_mode = mode
        self.history = nn.GRU(2 * self.card.embedding_dim + 3, width, batch_first=True).to(self.card.weight)
        self.history_score = nn.Linear(width, self.card.embedding_dim, bias=False).to(self.card.weight)
        self.register_buffer("history_is_prefix", torch.tensor(mode == "prefix"), persistent=True)

    def history_event(self, pack, picked, pack_number, pick_number):
        """Visible post-pick event; callers never pass the current pick before scoring it."""
        pack_vec = self.card(pack.long()).sum(-2) / PACK
        pick_vec = self.card(picked.long() + 1)
        return self.history_input(pack_vec, pick_vec, pack_number, pick_number)

    @staticmethod
    def history_input(first, second, pn, pk):
        direction = first.new_tensor(PASSING)[pn.long()]
        pos = torch.stack((pn / (ROUNDS - 1), pk / (PACK - 1), direction), dim=-1).to(first)
        return torch.cat((first, second, pos), dim=-1)

    def prefix_memory(self, pack, picked, pack_number, pick_number):
        events = self.history_event(pack[:, :-1], picked[:, :-1], pack_number[:, :-1], pick_number[:, :-1])
        zero = events.new_zeros((len(events), 1, self.history.hidden_size))
        if not events.shape[1]:
            return zero
        states, _ = self.history(events)
        return torch.cat((zero, states), dim=1)

    def advance_memory(self, memory, pack, picked, pack_number, pick_number):
        event = self.history_event(pack, picked, pack_number, pick_number).unsqueeze(1)
        state = None if memory is None else memory.unsqueeze(0)
        return self.history(event, state)[0].squeeze(1)

    def state_memory(self, pool, pack, pn, pk):
        pool_vec = self.card(pool.long()).sum(-2) / N_POS
        pack_vec = self.card(pack.long()).sum(-2) / PACK
        event = self.history_input(pack_vec, pool_vec, pn, pk)
        return self.history(event[:, None])[0].squeeze(1)

    def configure_updates(self, capacity):
        """The released weights are unchanged unless an explicit residual experiment is selected."""
        self.requires_grad_(capacity == "full")
        if capacity == "full":
            return
        if self.residual is None:
            self.residual = nn.Linear(
                self.head.in_features, 1, bias=False, device=self.head.weight.device, dtype=self.head.weight.dtype
            )
            nn.init.zeros_(self.residual.weight)
        self.residual.requires_grad_(True)
        if capacity == "last-block":
            self.encoder.layers[-1].requires_grad_(True)

    def score_features(self, features, pack, memory=None):
        logits = self.head(features)
        if self.residual is not None:
            logits = logits + self.residual(features)
        if memory is not None:
            logits = logits + (features * self.history_score(memory)[:, None]).sum(-1, keepdim=True)
        return to_vocab(logits.squeeze(-1), pack, self.n_cards)

    def forward(self, pool, pack, pack_number, pick_number, *, memory=None):
        if self.history_mode == "prefix" and memory is None:
            raise ValueError("prefix drafter requires an explicit history state")
        if self.history_mode == "state" and memory is None:
            memory = self.state_memory(pool, pack, pack_number, pick_number)
        return self.score_features(*self.padded_features(pool, pack, pack_number, pick_number), memory)

    def padded_features(self, pool, pack, pack_number, pick_number):
        b = pool.shape[0]
        pos = self.pos(pack_number.long() * self.position_stride + pick_number.long())[:, None] + self.kind.weight[0]
        pool_t = self.card(pool.long()) + self.kind.weight[1]
        pack_t = self.card(pack.long()) + self.kind.weight[2]
        x = torch.cat([pos, pool_t, pack_t], 1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=pool.device), pool == 0, pack == 0], 1)
        h = self.encoder(x, src_key_padding_mask=pad)
        return self.norm(h[:, 1 + pool.shape[1] :]), pack

    def packed_scores(self, cards, pack_number, pick_number, *, memory=None):
        """Score a round-width batch of nonzero pool cards followed by offered cards."""
        return self.score_features(*self.packed_features(cards, pack_number, pick_number), memory)

    def packed_features(self, cards, pack_number, pick_number):
        r, k = pack_number.long(), pick_number.long()
        positions = r * self.position_stride + k
        pool_width = positions if self.position_stride == PACK else r * (cards.shape[1] // (r + 1)) + k
        in_pack = torch.arange(cards.shape[1], device=cards.device) >= pool_width[:, None]
        tokens = self.card(cards.long()) + self.kind(in_pack.long() + 1)
        position = self.pos(positions)[:, None] + self.kind.weight[0]
        h = self.encoder(torch.cat([position, tokens], 1))
        # Earlier pool tokens still contribute to attention.
        last = self.position_stride
        pack = cards[:, -last:].masked_fill(~in_pack[:, -last:], 0)
        return self.norm(h[:, -last:]), pack


MODELS = {"mlp": PoolMLP, "transformer": DraftTransformer}
