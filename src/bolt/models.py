"""Draft models. Both take (pool, pack, pack_number, pick_number) and return a logit per card in
the vocabulary; cards not in the pack are masked to -inf.

Card ids are stored +1 so 0 can mean "empty slot".
"""

import re
from copy import deepcopy

import torch
from torch import nn

N_POS = 42  # 3 packs x 14 picks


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


class DraftTransformer(nn.Module):
    """Main model: one token per card in the pool and the pack, plus a draft-position token.
    Self-attention lets every pack card look at every pool card ("does this fit what I have?")
    and at the rest of the pack ("what will I lose by passing this?"). No sequence positions:
    a pool is a set."""

    def __init__(self, n_cards: int, d: int = 192, layers: int = 4, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_cards = n_cards
        self.card = nn.Embedding(n_cards + 1, d, padding_idx=0)
        self.kind = nn.Embedding(3, d)  # 0 position token, 1 pool card, 2 pack card
        self.pos = nn.Embedding(N_POS, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, pool, pack, pack_number, pick_number):
        b = pool.shape[0]
        pos = self.pos(pack_number.long() * 14 + pick_number.long())[:, None] + self.kind.weight[0]
        pool_t = self.card(pool.long()) + self.kind.weight[1]
        pack_t = self.card(pack.long()) + self.kind.weight[2]
        x = torch.cat([pos, pool_t, pack_t], 1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=pool.device), pool == 0, pack == 0], 1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        logits = self.head(h[:, 1 + pool.shape[1] :]).squeeze(-1)
        return to_vocab(logits, pack, self.n_cards)

    def packed_scores(self, cards, pack_number, pick_number):
        """Score a round-width batch of nonzero pool cards followed by offered cards."""
        positions = pack_number.long() * 14 + pick_number.long()
        in_pack = torch.arange(cards.shape[1], device=cards.device) >= positions[:, None]
        tokens = self.card(cards.long()) + self.kind(in_pack.long() + 1)
        position = self.pos(positions)[:, None] + self.kind.weight[0]
        h = self.encoder(torch.cat([position, tokens], 1))
        # Only the last 14 tokens can be offered cards. Earlier pool tokens still contribute to attention.
        pack = cards[:, -14:].masked_fill(~in_pack[:, -14:], 0)
        logits = self.head(self.norm(h[:, -14:])).squeeze(-1)
        return to_vocab(logits, pack, self.n_cards)


MODELS = {"mlp": PoolMLP, "transformer": DraftTransformer}
