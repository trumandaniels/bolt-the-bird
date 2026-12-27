"""Simulated draft tables. 8 seats, 3 packs of 14, passing left-right-left.

Packs are real opening packs from the 17lands data (pick 1 of each pack shows the full pack), so
we never have to model how Foundations boosters are put together. Seat 0 is the bot under test;
the other 7 seats are the human-imitation model, sampling picks the way people make them.
Many tables run at once, batched on the GPU.

Schedules, seeds, and opening packs import without PyTorch; only drafting a table loads it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .data import load_picks

if TYPE_CHECKING:
    import torch

SEATS, ROUNDS, PACK = 8, 3, 14
PASSING = (1, -1, 1)
SEED_VERSION = "premier-v1"
DRAFT_INPUTS = ("pool", "pack", "pack_number", "pick_number")


@dataclass(frozen=True)
class DraftFormat:
    picks: int = PACK
    passing: tuple[int, ...] = PASSING
    seats: int = SEATS

    def __post_init__(self):
        if not 2 <= self.picks <= 15 or self.seats < 2 or not self.passing or any(abs(s) != 1 for s in self.passing):
            raise ValueError("invalid synchronous draft format")

    @property
    def rounds(self):
        return len(self.passing)

    @property
    def positions(self):
        return self.picks * self.rounds

    def metadata(self):
        return {"picks": self.picks, "passing": list(self.passing), "seats": self.seats}


FOUNDATIONS = DraftFormat()


def keyed_seed(base: int, *parts) -> int:
    """Derive a CPU-independent stream key from explicit draft/game coordinates."""
    key = json.dumps([SEED_VERSION, base, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def _choices(logits, variates, temp):
    import torch

    cdf = (logits / temp).softmax(-1, dtype=torch.float64).cumsum(-1)
    cdf /= cdf[..., -1:].clone()
    return torch.searchsorted(cdf, variates[..., None].contiguous(), right=True).squeeze(-1)


def compact_pack(pack, size):
    """Preserve card order and duplicates while removing emptied, noncontiguous slots."""
    return pack[pack != 0].reshape(*pack.shape[:-1], size)


def forced_picks(pack):
    """A pack offers one legal card if all its nonzero slots contain the same ID."""
    card = pack.amax(-1)
    return ((pack == 0) | (pack == card[..., None])).all(-1), card


class DraftSeat:
    """One replay's per-seat memory. The model itself never owns a game's state."""

    def __init__(self, model):
        self.model = model
        self.recurrent = getattr(model, "history_mode", None) == "prefix"
        self.memory = None

    def _score(self, pool, pack, pn, pk, rows=None):
        if not self.recurrent:
            return self.model(pool, pack, pn, pk)
        memory = self.memory
        if memory is None:
            memory = self.model.card.weight.new_zeros((len(pack), self.model.history.hidden_size))
        elif rows is not None:
            memory = memory[rows]
        return self.model(pool, pack, pn, pk, memory=memory)

    def scores(self, pool, pack, pn, pk, skip_forced=False):
        if not skip_forced:
            return self._score(pool, pack, pn, pk)
        import torch

        forced, card = forced_picks(pack)
        free = (~forced).nonzero(as_tuple=True)[0]
        if len(free) == len(pack):
            return self._score(pool, pack, pn, pk)
        logits = torch.full((len(pack), self.model.n_cards), -torch.inf, device=pack.device)
        logits.scatter_(1, card.long()[:, None] - 1, 0.0)
        if len(free):
            logits[free] = self._score(pool[free], pack[free], pn[free], pk[free], free)
        return logits

    def advance(self, pack, picked, pn, pk):
        if self.recurrent:
            self.memory = self.model.advance_memory(self.memory, pack, picked, pn, pk)


def opening_packs(split: str) -> np.ndarray:
    """(n, 15) full 14-card opening packs (ids+1, zero-padded to the model's width)."""
    p = load_picks()
    m = (p["pick_number"] == 0) & (p["split"] == split) & ((p["pack"] > 0).sum(1) == PACK)
    return p["pack"][m]


def run_tables(
    packs: np.ndarray,
    n_tables: int,
    seat0,
    others,
    device,
    gen: torch.Generator,
    seat0_greedy: bool = False,
    temp: float = 1.0,
    *,
    opening=None,
    table_seeds=None,
    trace_all=False,
    compact=False,
    skip_forced=False,
    forced_prefix=None,
    layout=FOUNDATIONS,
):
    """Draft n_tables tables. seat0/others: models with the draft-model signature.

    Returns pools (T, 8, 42) of ids+1 in pick order, and seat 0's decision log for learning:
    dict of pool (T*42, 42), pack (T*42, 15), pack_number, pick_number, action (card id), and,
    when seat 0 samples, logits: the sampling policy's score for every card at each pick.
    Frozen sampling also records the chosen card's old_logp before the update.
    Pass materialized opening packs and one seed per table to replay a frozen schedule.
    trace_all additionally returns offers (T, 42, 8, 15) before selection.
    compact removes padding before scoring frozen states, without changing stored observations.
    skip_forced avoids scoring frozen single-choice rows and stores canonical singleton logits.
    forced_prefix overrides seat zero's specified picks with zero-based card IDs, -1 elsewhere.
    """
    import torch

    if opening is None and (skip_forced or forced_prefix is not None):
        raise ValueError("skipping forced picks or branching requires a frozen schedule")
    with torch.no_grad():
        return _run_tables(
            packs,
            n_tables,
            seat0,
            others,
            device,
            gen,
            seat0_greedy,
            temp,
            opening,
            table_seeds,
            trace_all,
            compact,
            skip_forced,
            forced_prefix,
            layout,
        )


def _run_tables(
    packs, T, seat0, others, device, gen, seat0_greedy, temp, opening, table_seeds, trace_all, compact, skip_forced,
    forced_prefix, layout,
):  # fmt: skip
    import torch

    seats, rounds, pack_size = layout.seats, layout.rounds, layout.picks
    pools = torch.zeros(T, seats, layout.positions, dtype=torch.int16, device=device)
    actor, neighbors = DraftSeat(seat0), DraftSeat(others)
    log = {k: [] for k in (*DRAFT_INPUTS, "action", "logits", "old_logp")}
    offers = []
    if forced_prefix is not None:
        forced_prefix = torch.as_tensor(forced_prefix, device=device, dtype=torch.long)
        if forced_prefix.shape != (T, layout.positions) or (forced_prefix < -1).any():
            raise ValueError("forced picks must match complete table rows")
    frozen = opening is not None
    if frozen:
        opening = torch.as_tensor(opening, device=device)
        if (
            opening.shape != (T, rounds, seats, pack_size + 1)
            or table_seeds is None
            or len(table_seeds) != T
            or not ((opening > 0).sum(-1) == pack_size).all()
        ):
            raise ValueError("frozen draft needs full opening packs and one stream seed per table")
        # Use 53 bits so division never rounds a variate up to 1.
        variates = torch.tensor(
            [
                (keyed_seed(seed, "seat0" if s == 0 else "neighbor", r, p, s) >> 11) / 2**53
                for seed in table_seeds
                for r in range(rounds)
                for p in range(pack_size)
                for s in range(seats)
            ],
            dtype=torch.float64,
            device=device,
        ).reshape(T, rounds, pack_size, seats)
    else:
        all_packs = torch.as_tensor(packs, device=device)
    for rnd, direction in enumerate(layout.passing):
        if frozen:
            cur = opening[:, rnd].clone()
        else:
            idx = torch.randint(len(packs), (T * seats,), generator=gen, device="cpu").to(device)
            cur = all_packs[idx].reshape(T, seats, -1).clone()
        for k in range(pack_size):
            pos = rnd * pack_size + k
            pn = torch.full((T * seats,), rnd, dtype=torch.int8, device=device)
            pk = torch.full((T * seats,), k, dtype=torch.int8, device=device)
            if frozen:
                pool = pools[:, :, :pos] if compact else pools
                pack = compact_pack(cur, pack_size - k) if compact else cur
                l0 = actor.scores(pool[:, 0], pack[:, 0], pn[:T], pk[:T], skip_forced)
                l_other = neighbors.scores(
                    pool[:, 1:].reshape(T * (seats - 1), pool.shape[-1]),
                    pack[:, 1:].reshape(T * (seats - 1), pack.shape[-1]),
                    pn[: T * (seats - 1)],
                    pk[: T * (seats - 1)],
                    skip_forced,
                ).reshape(T, seats - 1, -1)
                u = variates[:, rnd, k]
                choice0 = l0.argmax(1) if seat0_greedy else _choices(l0, u[:, 0].contiguous(), temp)
                choice = _choices(l_other, u[:, 1:].contiguous(), 1.0)
                if not seat0_greedy:
                    log["logits"].append(l0 / temp)
            else:
                logits = neighbors.scores(pools.reshape(T * seats, -1), cur.reshape(T * seats, -1), pn, pk)
                logits = logits.reshape(T, seats, -1)
                l0 = actor.scores(pools[:, 0], cur[:, 0], pn[:T], pk[:T])
                if seat0_greedy:
                    choice0 = l0.argmax(1)
                else:
                    choice0 = (
                        torch.multinomial(torch.softmax(l0 / temp, 1).cpu(), 1, generator=gen).squeeze(1).to(device)
                    )
                    log["logits"].append(l0 / temp)
                probs = torch.softmax(logits[:, 1:].reshape(T * (seats - 1), -1), 1).cpu()
                choice = torch.multinomial(probs, 1, generator=gen).squeeze(1).to(device).reshape(T, seats - 1)
            if forced_prefix is not None:
                action = forced_prefix[:, pos]
                choice0 = torch.where(action >= 0, action, choice0)
            if frozen and not seat0_greedy:
                sampled = log["logits"][-1]
                log["old_logp"].append(sampled.log_softmax(-1).gather(1, choice0[:, None]).squeeze(1))
            choice = torch.cat([choice0[:, None], choice], 1)  # (T, 8) card ids
            if actor.recurrent:
                actor.advance(cur[:, 0], choice0, pn[:T], pk[:T])
            if neighbors.recurrent:
                first_seat = 1 if frozen else 0
                other_picks = choice[:, first_seat:].reshape(-1)
                neighbors.advance(
                    cur[:, first_seat:].reshape(len(other_picks), -1),
                    other_picks,
                    pn[: len(other_picks)],
                    pk[: len(other_picks)],
                )
            if trace_all:
                offers.append(cur)
            log["pool"].append(pools[:, 0].clone())
            log["pack"].append(cur[:, 0].clone())
            log["pack_number"].append(pn[:T])
            log["pick_number"].append(pk[:T])
            log["action"].append(choice0)
            # take the card: clear the first matching slot in each pack
            match = cur == (choice[..., None] + 1).to(cur.dtype)
            if frozen and not match.any(-1).all():
                raise ValueError(f"illegal simulated pick at round {rnd}, pick {k}")
            first = match & (match.cumsum(-1) == 1)
            cur = cur.masked_fill(first, 0)
            pools[:, :, pos] = (choice + 1).to(torch.int16)
            cur = torch.roll(cur, direction, dims=1)
    log = {k: torch.stack(v, 1).reshape(T * layout.positions, *v[0].shape[1:]) for k, v in log.items() if v}
    if trace_all:
        log["offers"] = torch.stack(offers, 1)
    return pools, log


def late_replay_boundary(layout=FOUNDATIONS):
    """Zero-based first decision with fewer remaining passes than seats in the final round."""
    return max((layout.rounds - 1) * layout.picks, layout.positions - layout.seats)


def replay_late(model, packs, picked, step, alternatives, *, layout=FOUNDATIONS):
    """Use historical offers only: each branch recomputes its own continuation picks and state."""
    import torch

    if not late_replay_boundary(layout) <= step < layout.positions - 1 or len(packs) != layout.positions:
        raise ValueError("historical continuation is safe only after the last possible wheel")
    offers = torch.as_tensor(packs)
    choices = torch.as_tensor(picked)
    options = torch.as_tensor(alternatives)
    if len(options) != 2 or options[0] == options[1]:
        raise ValueError("expected two distinct alternatives")
    pool = torch.zeros((2, layout.positions), dtype=torch.long)
    actor = DraftSeat(model)
    with torch.no_grad():
        for t, offer in enumerate(offers):
            r, p = divmod(t, layout.picks)
            pn, pk = torch.full((2,), r), torch.full((2,), p)
            offer = offer[None].expand(2, -1)
            if t < step:
                action = choices[t].expand(2)
            elif t == step:
                action = options
            else:
                forced, card = forced_picks(offer[:1])
                action = (card.long() - 1).expand(2) if forced[0] else actor.scores(pool, offer, pn, pk).argmax(-1)
            if not (offer == action[:, None] + 1).any(-1).all():
                raise ValueError("counterfactual picks must be legal in the observed offer")
            actor.advance(offer, action, pn, pk)
            pool[:, t] = action + 1
    return pool[:, None]


def pools_to_counts(pools: torch.Tensor, n_cards: int) -> np.ndarray:
    """(..., 42) ids+1 -> (..., n_cards) counts."""
    import torch

    flat = pools.reshape(-1, pools.shape[-1]).long()
    out = torch.zeros(flat.shape[0], n_cards + 1, device=flat.device)
    out.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
    return out[:, 1:].reshape(*pools.shape[:-1], n_cards).cpu().numpy()
