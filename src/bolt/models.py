"""Draft models. Both take (pool, pack, pack_number, pick_number) and return a logit per card in
the vocabulary; cards not in the pack are masked to -inf.

Card ids are stored +1 so 0 can mean "empty slot".
"""

import torch
from torch import nn

from .sim import PACK, PASSING, ROUNDS

N_POS = ROUNDS * PACK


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

    def forward(self, pool, pack, pack_number, pick_number):
        pos = pack_number.long() * 14 + pick_number.long()
        h = self.mlp(self.pool_emb(pool.long()).sum(1) / 8 + self.pos(pos))
        c = self.card_emb(pack.long())
        logits = (c * h[:, None]).sum(-1) + self.card_bias(pack.long()).squeeze(-1)
        return to_vocab(logits, pack, self.n_cards)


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
        pos = self.pos(pack_number.long() * 14 + pick_number.long())[:, None] + self.kind.weight[0]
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
        positions = pack_number.long() * 14 + pick_number.long()
        in_pack = torch.arange(cards.shape[1], device=cards.device) >= positions[:, None]
        tokens = self.card(cards.long()) + self.kind(in_pack.long() + 1)
        position = self.pos(positions)[:, None] + self.kind.weight[0]
        h = self.encoder(torch.cat([position, tokens], 1))
        # Only the last 14 tokens can be offered cards. Earlier pool tokens still contribute to attention.
        pack = cards[:, -14:].masked_fill(~in_pack[:, -14:], 0)
        return self.norm(h[:, -14:]), pack


MODELS = {"mlp": PoolMLP, "transformer": DraftTransformer}
