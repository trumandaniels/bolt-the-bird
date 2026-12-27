"""Pieces of the reinforcement-learning loop that are worth testing on their own."""

from collections import defaultdict

import numpy as np
import torch
from torch import nn

from .sim import DRAFT_INPUTS, FOUNDATIONS, PACK, ROUNDS, forced_picks


def packed_draft_scorer(log, *, cache_model=None):
    """Pack the collected rows once, then score each minibatch in its original row order."""
    round_number = log["pack_number"]
    local = torch.empty_like(round_number, dtype=torch.long)
    by_round = {}
    for rnd in range(ROUNDS):
        rows = (round_number == rnd).nonzero(as_tuple=True)[0]
        if not len(rows):
            continue
        width = PACK * (rnd + 1)
        padded = torch.cat((log["pool"][rows, : width - 1], log["pack"][rows]), dim=1)
        packed = padded[padded != 0].reshape(len(rows), width)
        features = None
        if cache_model is not None:
            with torch.no_grad():
                features = cache_model.packed_features(packed, round_number[rows], log["pick_number"][rows])
        by_round[rnd] = packed, features
        local[rows] = torch.arange(len(rows), device=rows.device)

    def score(model, idx, memory=None):
        rounds = round_number[idx]
        groups, scores = [], []
        for rnd, (cards, features) in by_round.items():
            pos = (rounds == rnd).nonzero(as_tuple=True)[0]
            if len(pos) == 0:
                continue
            rows = idx[pos]
            context = None if memory is None else memory[pos]
            if model is cache_model:
                logits = model.score_features(*(feature[local[rows]] for feature in features), context)
            else:
                logits = model.packed_scores(
                    cards[local[rows]], round_number[rows], log["pick_number"][rows], memory=context
                )
            if len(pos) == len(idx):
                return logits
            groups.append(pos)
            scores.append(logits)
        return torch.cat(scores)[torch.cat(groups).argsort()]

    return score


def masked_kl(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """KL(policy || ref) per row, over the cards actually in the pack.

    Cards not in the pack have logit -inf. The out-of-pack slots are zeroed *before* any arithmetic:
    -inf - -inf is NaN, and torch.where only hides that in the forward pass. Its gradient still comes
    back NaN, and on Apple GPUs a NaN-poisoned model hung the machine (2026-11-04).
    """
    valid = torch.isfinite(logits)
    lp = torch.log_softmax(logits, 1).masked_fill(~valid, 0.0)
    lq = torch.log_softmax(ref_logits, 1).masked_fill(~valid, 0.0)
    return (lp.exp() * valid * (lp - lq)).sum(1)


def ppo_loss(logits, ref_logits, act, old_lp, adv, clip: float, kl_coef: float):
    """PPO's clipped objective for one minibatch of picks, plus the same KL leash to the human model.

    `old_lp` is each chosen card's log-probability when the drafts were played. The ratio between
    now and then is clipped to [1 - clip, 1 + clip], so a pick whose probability has already moved
    that far gets no further push from this batch. That is what lets PPO take several steps on the
    same games safely. With the policy unchanged (ratio 1) the gradient is exactly REINFORCE's.
    Returns (loss, stats) with the share of clipped picks and the KL to the human model.
    """
    lp = torch.log_softmax(logits, 1).gather(1, act[:, None]).squeeze(1)  # the chosen card is in the pack
    ratio = torch.exp(lp - old_lp)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    kl = masked_kl(logits, ref_logits)
    loss = (-surrogate + kl_coef * kl).mean()
    with torch.no_grad():
        clipped = ((ratio - 1).abs() > clip).float().mean().item()
    return loss, {"clipped": clipped, "kl": kl.mean().item()}


def terminal_advantages(table, step, value, rewards, lam=1.0):
    """GAE with gamma=1 and only a terminal reward, in the original row order."""
    width, remainder = divmod(len(value), len(rewards))
    positions = table.long() * width + step
    order = positions.argsort()
    if remainder or not width or not torch.equal(positions[order], torch.arange(len(value), device=value.device)):
        raise ValueError("Premier advantages require complete, nonoverlapping draft trajectories")
    value = value.detach()
    if lam == 1:
        return rewards[table] - value
    v = value[order].unflatten(0, (len(rewards), width))
    end = rewards - v[:, -1]
    advantage = torch.empty_like(v)
    advantage[:, -1] = end
    for t in range(v.shape[1] - 2, -1, -1):
        end = v[:, t + 1] - v[:, t] + lam * end
        advantage[:, t] = end
    return torch.empty_like(value).index_copy_(0, order, advantage.flatten())


class DraftCritic(nn.Module):
    """Training-only estimate of final win rate from pre-action counts."""

    def __init__(self, n_cards, *, privileged=False):
        super().__init__()
        self.privileged = privileged
        self.net = nn.Sequential(nn.Linear((8 if privileged else 2) * n_cards + 2, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, features):
        return self.net(features).squeeze(-1).sigmoid()


def draft_counts(ids, n_cards):
    flat = ids.reshape(-1, ids.shape[-1]).long()
    count = torch.zeros(len(flat), n_cards + 1, dtype=torch.float32, device=flat.device)
    count.scatter_add_(1, flat, torch.ones_like(flat, dtype=count.dtype))
    return count[:, 1:].reshape(*ids.shape[:-1], n_cards)


def draft_sequence(model, offers, picks, *, layout=FOUNDATIONS):
    """Score complete visible trajectories; the current selection is not part of its input."""
    pos = torch.arange(offers.shape[1], device=offers.device)
    before = pos[None, :] < pos[:, None]
    pools = (picks[:, None, :].long() + 1).masked_fill(~before, 0)
    pn = (pos // layout.picks).expand_as(picks)
    pk = (pos % layout.picks).expand_as(picks)
    inputs = tuple(x.flatten(0, 1) for x in (pools, offers, pn, pk))
    memory = None
    if model.history_mode == "prefix":
        memory = model.prefix_memory(offers, picks, pn, pk).flatten(0, 1)
    elif model.history_mode == "state":
        memory = model.state_memory(*inputs)
    logits = model(*inputs, memory=memory)
    return logits.reshape(*picks.shape, model.n_cards), pools, memory


def branch_candidates(model, offers, picks, start, stop, size, seed):
    """A predeclared mixture of close top-two decisions and uniform legal controls."""
    with torch.no_grad():
        logits, _, _ = draft_sequence(model, offers, picks)
    top, actions = logits[:, start:stop].topk(2, dim=-1)
    margins = (top[..., 0] - top[..., 1]).flatten()
    eligible = margins.isfinite().nonzero(as_tuple=True)[0]
    size = min(size, len(eligible))
    ranked = eligible[margins[eligible].argsort(stable=True)]
    near, rest = ranked[: size // 2], ranked[size // 2 :]
    gen = torch.Generator().manual_seed(seed)
    random_rows = rest[torch.randperm(len(rest), generator=gen)[: size - len(near)]]
    return [
        (label, i, j + start, actions[i, j].tolist(), float(margins[row]))
        for label, subset in (("close", near), ("random", random_rows))
        for row in subset.tolist()
        for i, j in [divmod(row, stop - start)]
    ]


def learn_branch_preferences(model, opt, offers, picks, indexes, steps, actions, gains, weight):
    if not len(gains) or not np.any(gains):
        return None
    logits, _, _ = draft_sequence(model, offers, picks)
    values = logits[indexes, steps].gather(1, torch.as_tensor(actions))
    evidence = torch.as_tensor(gains, dtype=values.dtype)
    # A paired margin is a soft probability, not a hard winner from one decisive game.
    loss = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            values[:, 0] - values[:, 1], (1 + evidence) / 2, weight=evidence.abs(), reduction="sum"
        )
        / evidence.abs().sum()
    )
    opt.zero_grad(set_to_none=True)
    (weight * loss).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def corrected_returns(prediction, played, included, inclusion):
    """Known random inclusion estimate; unobserved outcomes never enter the calculation."""
    prediction, played, included = (
        np.asarray(prediction, dtype=float),
        np.asarray(played),
        np.asarray(included, dtype=bool),
    )
    probability = np.broadcast_to(inclusion, prediction.shape)
    if (
        prediction.shape != played.shape or included.shape != prediction.shape
        or not np.isfinite(prediction).all() or not np.isfinite(played[included]).all()
        or not ((probability > 0) & (probability <= 1)).all()
    ):  # fmt: skip
        raise ValueError("invalid predictions, observed outcomes, or inclusion probabilities")
    adjusted = prediction.copy()
    adjusted[included] += (played[included] - prediction[included]) / probability[included]
    return adjusted


def fidelity_diagnostics(model, log, predictions, returns, sampled, correction, probability, seconds):
    """One score-function gradient probe with a common baseline, not a clipped PPO claim."""
    n = len(returns)
    pos = len(log["action"]) // n
    pack = log["pack"].reshape(n, pos, -1)
    picks = log["action"].reshape(n, pos)
    logits, _, _ = draft_sequence(model, pack, picks)
    lp = logits.log_softmax(-1).gather(-1, picks.long()[..., None]).squeeze(-1).mean(-1)
    gradients = []
    weight = model.head.weight if model.head.weight.requires_grad else model.residual.weight
    for value in (returns, predictions, correction):
        adv = torch.as_tensor(value - predictions.mean(), dtype=lp.dtype)
        (grad,) = torch.autograd.grad((adv * lp).mean(), (weight,), retain_graph=len(gradients) < 2)
        gradients.append(grad.detach().flatten().numpy())
    full, cheap, adjusted = gradients

    def correlation(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None

    return {
        "kept": int(sampled.sum()),
        "probability": probability,
        "prediction_correlation": correlation(predictions, returns),
        "played_mean": float(returns.mean()),
        "corrected_mean": float(correction.mean()),
        "gradient_prediction_correlation": correlation(full, cheap),
        "gradient_corrected_correlation": correlation(full, adjusted),
        "gradient_squared_error": float(np.sum((adjusted - full) ** 2)),
        "conditional_reward_mean_variance_bound": float(
            ((1 - probability) / probability * np.sum((returns - predictions) ** 2)) / (n * (n - 1))
        ),
        "played_batch_seconds": seconds,
    }


def history_targets(
    task, offers, picks, n_cards, *, pools=None, decks=None, labeled=None, horizon=3, layout=FOUNDATIONS
):
    """Counts and copy exposures for an auxiliary objective, separate from all actor inputs."""
    if task == "maindeck":
        before = draft_counts(pools, n_cards)
        available = labeled[:, None, None]
        return torch.minimum(before, decks[:, None]) * available, before * available
    offered = draft_counts(offers, n_cards)
    rounds, pack, seats = layout.rounds, layout.picks, layout.seats
    by_round = offered.reshape(len(picks), rounds, pack, n_cards)
    target, exposure = torch.zeros_like(by_round), torch.zeros_like(by_round)
    if task == "wheel" and pack > seats:
        passed = by_round[:, :, :-seats].clone()
        chosen = picks.long().reshape(len(picks), rounds, pack)[:, :, :-seats, None]
        passed.scatter_add_(-1, chosen, -torch.ones_like(chosen, dtype=passed.dtype))
        returned = by_round[:, :, seats:]
        complete = returned.sum(-1) == torch.arange(pack - seats, 0, -1, device=picks.device)
        full_offer = passed.sum(-1) == torch.arange(pack - 1, seats - 1, -1, device=picks.device)
        valid = (returned <= passed).all(-1) & complete & full_offer
        exposure[:, :, :-seats] = passed * valid[..., None]
        target[:, :, :-seats] = returned * valid[..., None]
    elif task == "future" and horizon < pack:
        for k in range(1, horizon + 1):
            target[:, :, :-horizon] += by_round[:, :, k : k + pack - horizon]
        exposure[:, :, :-horizon] = 1
    return target.reshape_as(offered), exposure.reshape_as(offered)


def critic_inputs(critic, log, pools, frozen, split, tables, n_cards):
    visible = (
        draft_counts(log["pool"], n_cards) / (ROUNDS * PACK),
        draft_counts(log["pack"], n_cards) / PACK,
        log["pack_number"][:, None].float() / (ROUNDS - 1),
        log["pick_number"][:, None].float() / (PACK - 1),
    )
    if not critic.privileged:
        return torch.cat(visible, dim=1)
    opening = torch.as_tensor(frozen.packs(split)[[table["packs"] for table in tables]]).flatten(2)
    per_round = draft_counts(opening, n_cards) / opening.shape[-1]
    field = frozen.field(split)
    field_counts = (
        torch.stack(
            [
                torch.bincount(
                    torch.as_tensor(tuple(card for key in t["deals"] for card in field[key])),
                    minlength=n_cards,
                ).float()
                / len(t["deals"])
                for t in tables
            ]
        )
        / 40
    )
    schedule = torch.cat((per_round.flatten(1), field_counts), dim=1).repeat_interleave(ROUNDS * PACK, dim=0)
    offers = log["offers"][:, :, 1:].flatten(2)
    other_offers = draft_counts(offers, n_cards) / offers.shape[-1]
    other_picks = draft_counts(pools[:, 1:].transpose(1, 2), n_cards)
    prior = (other_picks.cumsum(1) - other_picks) / ((ROUNDS * PACK) * pools.shape[1])
    return torch.cat((*visible, schedule, other_offers.flatten(0, 1), prior.flatten(0, 1)), dim=1)


def learn_draft(model, ref, opt, log, reward, args, seed, *, critic=None):
    """One clipped PPO update; learner rows may be shuffled only after computing returns."""
    n = len(log["action"])
    actions = log["action"].long()
    rows = torch.arange(n)
    width = n // len(reward)
    recurrent = any(getattr(policy, "history_mode", None) == "prefix" for policy in (model, ref))
    if recurrent:
        width = PACK * ROUNDS
        # Recompute each complete prefix with current parameters, not minibatch-stale GRU state.
        trajectory_rows = rows.reshape(-1, width)

        def split(order):
            return (trajectory_rows[idx].flatten() for idx in order.split(max(args.minibatch // width, 1)))

        batches = list(split(torch.arange(len(trajectory_rows))))
    else:
        batches = list(rows.split(args.minibatch))
    packed = getattr(args, "learner_layout", "padded") == "packed"
    cache_model = model if getattr(args, "capacity", "full") == "residual" else None
    forced = forced_picks(log["pack"])[0] if getattr(args, "skip_forced", False) or critic is not None else None

    def padded(policy, idx, memory=None):
        inputs = (log[key][idx] for key in DRAFT_INPUTS)
        return policy(*inputs) if memory is None else policy(*inputs, memory=memory)

    scorer = packed_draft_scorer(log, cache_model=cache_model) if packed else padded
    ref_scorer = scorer
    if cache_model is not None and not packed:
        with torch.no_grad():
            groups = [model.padded_features(*(log[key][idx] for key in DRAFT_INPUTS)) for idx in batches]
            features, pack = (torch.cat(group) for group in zip(*groups, strict=True))

        def scorer(policy, idx, memory=None):
            return policy.score_features(features[idx], pack[idx], memory)

    def score_rows(policy, idx, score):
        mode = getattr(policy, "history_mode", None)
        memory = None
        if mode == "prefix":
            grouped = idx.reshape(-1, width)
            memory = policy.prefix_memory(
                log["pack"][grouped], actions[grouped], log["pack_number"][grouped], log["pick_number"][grouped]
            ).flatten(0, 1)
        elif mode == "state":
            memory = policy.state_memory(*(log[key][idx] for key in DRAFT_INPUTS))
        if not getattr(args, "skip_forced", False):
            return score(policy, idx, memory)
        free = (~forced[idx]).nonzero(as_tuple=True)[0]
        if len(free) == len(idx):
            return score(policy, idx, memory)
        logits = torch.full((len(idx), policy.n_cards), -torch.inf)
        logits.scatter_(1, actions[idx, None], 0.0)
        if len(free):
            logits = logits.index_copy(0, free, score(policy, idx[free], None if memory is None else memory[free]))
        return logits

    value_target = None
    if critic is None:
        advantage = torch.as_tensor((reward - reward.mean()) / (reward.std() + 1e-6), dtype=torch.float32)
        advantage = advantage.repeat_interleave(n // len(reward))
    else:
        returns = torch.as_tensor(reward, dtype=torch.float32)
        table, step = log["table"], log["step"]
        value_target = returns[table]
        advantage = terminal_advantages(table, step, log["value"], returns, args.gae_lambda)
        free = advantage[~forced]
        if len(free):
            advantage = (advantage - free.mean()) / (free.std(unbiased=False) + 1e-6)
        advantage = advantage.masked_fill(forced, 0.0)

    with torch.no_grad():
        sampled = log.get("logits")
        if sampled is None:
            sampled = torch.cat([score_rows(model, idx, scorer) for idx in batches])
        anchor = torch.cat([score_rows(ref, idx, ref_scorer) for idx in batches])
        old = log.get("old_logp")
        if old is None:
            old = sampled.log_softmax(1).gather(1, actions[:, None]).squeeze(1)
    gen = torch.Generator().manual_seed(seed)
    totals, steps = defaultdict(float), 0
    parameters = [p for p in model.parameters() if p.requires_grad]
    actor_parameters = tuple(parameters)
    if critic is not None:
        parameters.extend(critic.parameters())
    for _ in range(args.epochs):
        batches = (
            split(torch.randperm(len(trajectory_rows), generator=gen))
            if recurrent
            else torch.randperm(n, generator=gen).split(args.minibatch)
        )
        for idx in batches:
            logits = score_rows(model, idx, scorer)
            if critic is None:
                loss, row = ppo_loss(logits, anchor[idx], actions[idx], old[idx], advantage[idx], args.clip, args.kl)
            else:
                valid = ~forced[idx]
                if valid.any():
                    use = idx[valid]
                    loss, row = ppo_loss(
                        logits[valid], anchor[use], actions[use], old[use], advantage[use], args.clip, args.kl
                    )
                else:
                    loss, row = 0.0, {"clipped": 0.0, "kl": 0.0}
                mse = (critic(log["critic"][idx]) - value_target[idx]).square().mean()
                loss = loss + mse
                totals["value_mse"] += mse.item()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite Premier PPO loss")
            opt.zero_grad(set_to_none=True)
            if loss.requires_grad:
                loss.backward()
            if critic is None and not logits.requires_grad:
                # Preserve Adam momentum for singleton actor batches.
                for parameter in actor_parameters:
                    parameter.grad = torch.zeros_like(parameter)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                lp = logits.log_softmax(1)
                legal = torch.isfinite(lp)
                lp = lp.masked_fill(~legal, 0.0)
                totals["reference_kl"] += row["kl"]
                totals["policy_kl"] += masked_kl(logits, sampled[idx]).mean().item()
                totals["entropy"] += -(lp.exp() * legal * lp).sum(1).mean().item()
                totals["clipped"] += row["clipped"]
                totals["grad_norm"] += norm.item()
            steps += 1
    report = {key: value / steps for key, value in totals.items()}
    if critic is not None:
        error = (log["value"] - value_target).square()
        report["collection_value_mse_by_pick"] = [error[step == t].mean().item() for t in range(int(step.max()) + 1)]
    return report
