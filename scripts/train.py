"""Train a draft model on human picks; report test accuracy in the same format as the baselines.

python scripts/train.py --model mlp
python scripts/train.py --model transformer --epochs 3
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# isort: split
from bolt.data import DATA, load_cards, load_picks, subset
from bolt.evaluate import report
from bolt.premier import atomic_json

# isort: split
from bolt.models import MODELS, OraclePoolMLP, PoolMLP, oracle_features
from bolt.premier_data import draft_histories, file_digest

FIELDS = ["pool", "pack", "pack_number", "pick_number", "pick"]


def tensors(d: dict) -> dict:
    out = {k: torch.from_numpy(d[k].astype(np.int64) if k == "pick" else d[k]) for k in FIELDS}
    out["pool"] = out["pool"][:, :42]  # pool before a pick never exceeds 41
    return out


def batches(t: dict, bs: int, device, shuffle: bool, rng=None):
    n = len(t["pick"])
    order = torch.from_numpy(rng.permutation(n)) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        idx = order[i : i + bs]
        yield {k: v[idx].to(device) for k, v in t.items()}


@torch.no_grad()
def predict(model, t: dict, device, bs=4096) -> np.ndarray:
    model.eval()
    out = []
    for b in batches(t, bs, device, False):
        out.append(model(b["pool"], b["pack"], b["pack_number"], b["pick_number"]).argmax(1).cpu())
    model.train()
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="mlp")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-wr", type=float, default=0.0, help="train only on drafters at/above this win-rate bucket")
    ap.add_argument("--limit", type=int, default=0, help="train on the first N picks only (smoke test)")
    ap.add_argument("--init", default="", help="start from this checkpoint (fine-tuning)")
    ap.add_argument("--name", default="", help="results/checkpoint name (default: the model name)")
    a = ap.parse_args()
    name = a.name or a.model

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cards = load_cards()
    picks = load_picks()
    train = subset(picks, (picks["split"] == "train") & (picks["user_wr"] >= a.min_wr))
    if a.limit:
        train = subset(train, np.arange(len(train["pick"])) < a.limit)
    val, test = subset(picks, picks["split"] == "val"), subset(picks, picks["split"] == "test")
    tt, tv, tte = tensors(train), tensors(val), tensors(test)
    print(f"{a.model} on {device}: train {len(train['pick']):,}  val {len(val['pick']):,}  test {len(test['pick']):,}")

    model = MODELS[a.model](len(cards)).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device))
        print(
            f"fine-tuning from {a.init}; before: val acc {float((predict(model, tv, device) == val['pick']).mean()):.1%}"
        )
    print(f"params {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train["pick"]) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)

    history, step, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        run = 0.0
        for b in batches(tt, a.bs, device, True, rng):
            loss = F.cross_entropy(model(b["pool"], b["pack"], b["pack_number"], b["pick_number"]), b["pick"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run += loss.item() if step % 50 == 0 else 0
            if step % 1000 == 0:
                print(f"  step {step}/{steps}  loss {run / 20:.3f}  {time.time() - t0:.0f}s", flush=True)
                run = 0.0
        val_acc = float((predict(model, tv, device) == val["pick"]).mean())
        history.append({"epoch": ep + 1, "val_acc": val_acc, "seconds": round(time.time() - t0)})
        print(f"epoch {ep + 1}: val acc {val_acc:.1%}", flush=True)

    r = report(name, predict(model, tte, device), test)
    r.update(history=history, args=vars(a))
    out = DATA.parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(r, indent=1))
    ck = DATA.parent / "checkpoints"
    ck.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ck / f"{name}.pt")


def _sample(data, n, rng, offset=0):
    packs, picks = data
    if n > len(picks):
        raise ValueError(f"requested {n} drafts but only {len(picks)} available; increase --rows")
    indices = rng.choice(len(picks), n, replace=False)
    offers = torch.from_numpy(packs[indices]).long()
    chosen = torch.from_numpy(picks[indices]).long()
    if offset:
        offers[offers != 0] += offset
        chosen[chosen >= 0] += offset
    return offers, chosen


def _decisions(model, packs, picks):
    logits = model.history_logits(packs, picks)
    # A padded position has no offers. Give it one neutral slot so its loss is zero.
    logits[:, :, 0].masked_fill_(picks == -1, 0)
    labels = (packs == picks.unsqueeze(-1) + 1).long().argmax(-1)
    free = logits.isfinite().sum(-1) > 1
    loss = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    return loss, (logits.argmax(-1) == labels) & free, free


def _fit(model, opt, data, start, end, seed):
    t = time.monotonic()
    rng = torch.Generator().manual_seed(seed)
    for _ in range(2):
        for idx in (start + torch.randperm(end - start, generator=rng)).split(8):
            loss, _, free = _decisions(model, data[0][idx], data[1][idx])
            opt.zero_grad(set_to_none=True)
            (loss.sum() / free.sum().clamp_min(1)).backward()
            opt.step()
    return time.monotonic() - t


@torch.no_grad()
def _measure(model, val):
    rows = []
    for packs, picks in zip(val[0].split(64), val[1].split(64), strict=True):
        loss, hit, free = _decisions(model, packs, picks)
        rows.append(torch.stack((hit.sum(1), loss.sum(1), free.sum(1)), dim=1))
    return torch.cat(rows).numpy().astype(float)


def _curve(rows):
    # Keep whole drafts paired and resample the same seeds for both arms.
    out = {}
    for budget, arms in rows.items():
        totals = {name: np.stack(values) for name, values in arms.items()}
        counts = totals["scratch"][0, :, 2]
        denom = counts.sum()
        metrics = {"decisions": int(denom), "drafts": len(counts)}
        for name, values in totals.items():
            acc, loss = values[:, :, :2].sum(1).mean(0) / denom
            metrics[name] = {"accuracy": acc, "nll": loss}
        diff = totals["transfer"][:, :, 0] - totals["scratch"][:, :, 0]
        rng = np.random.default_rng(42)
        samples = []
        for _ in range(2000):
            seeds = rng.integers(len(diff), size=len(diff))
            drafts = rng.integers(len(counts), size=len(counts))
            samples.append(diff[seeds][:, drafts].mean(0).sum() / counts[drafts].sum())
        metrics["gain_by_seed"] = (diff.sum(1) / denom).tolist()
        metrics["gain_95"] = np.quantile(samples, [0.025, 0.975]).tolist()
        out[budget] = metrics
    return out


def _experiment(args, datasets, target):
    features, histories = datasets[target]
    sources = [code for code in datasets if code != target]
    shared = torch.cat([datasets[s][0] for s in sources])
    val = tuple(torch.from_numpy(a).long() for a in histories["val"])
    rows = {n: {k: [] for k in ("id", "scratch", "transfer")} for n in [0, *args.budgets]}
    timings = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        train = _sample(histories["train"], args.budgets[-1], rng)
        offset, parts = 0, []
        for code in sources:
            facts, data = datasets[code]
            parts.append(_sample(data["train"], args.source, rng, offset))
            offset += len(facts)
        pretrain = tuple(torch.cat(x) for x in zip(*parts, strict=True))
        torch.manual_seed(seed)
        source = OraclePoolMLP(shared)
        scratch = source.adapt(features)
        seconds = {
            "pretrain": _fit(
                source, torch.optim.AdamW(source.parameters(), lr=args.lr), pretrain, 0, len(pretrain[0]), seed
            )
        }
        models = {"id": PoolMLP(len(features), d=32), "scratch": scratch, "transfer": source.adapt(features)}
        for name, model in models.items():
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            start = 0
            seconds[name] = []
            for end, arms in rows.items():
                if end:
                    seconds[name].append(_fit(model, opt, train, start, end, seed + end))
                    if args.save:
                        frozen = model.as_pool_mlp() if isinstance(model, OraclePoolMLP) else model
                        torch.save(frozen.state_dict(), args.out / f"{target}-{seed}-{end}-{name}.pt")
                arms[name].append(_measure(model, val))
                start = end
        timings.append(seconds)
        print(target, seed, seconds, flush=True)
    return {"sources": sources, "seconds": timings, "curve": _curve(rows)}


def transfer():
    ap = argparse.ArgumentParser(
        description="Leave one Premier set out; compare ID, Oracle scratch and Oracle transfer."
    )
    ap.add_argument(
        "--root", type=Path, default=DATA.parent, help="contains data/raw draft CSV.gz and assets/*_oracle.json"
    )
    ap.add_argument("--sets", nargs="+", default=["FDN", "DFT", "TDM", "EOE"])
    ap.add_argument("--rows", type=int, default=16384 * 42, help="row prefix per archive")
    ap.add_argument("--source", type=int, default=2048, help="training drafts per source set")
    ap.add_argument("--budgets", type=int, nargs="+", default=[128, 1024, 8192], help="cumulative target drafts")
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--save", action="store_true", help="save folded PoolMLP checkpoints for field evaluation")
    ap.add_argument("--out", type=Path, required=True, help="new experiment directory")
    args = ap.parse_args(sys.argv[2:])
    if len(set(args.sets)) != len(args.sets) or len(args.sets) < 2:
        ap.error("need at least two distinct expansions")
    if args.budgets != sorted(set(args.budgets)) or min(args.rows, args.source, *args.budgets) < 1:
        ap.error("positive sizes and strictly increasing budgets required")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        ap.error("need distinct nonnegative seeds")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    report_data = {
        "config": {k: v for k, v in vars(args).items() if k not in ("root", "out")},
        "torch": str(torch.__version__),
        "inputs": {},
        "targets": {},
    }
    datasets = {}
    for code in args.sets:
        path = args.root / "data/raw" / f"draft_data_public.{code}.PremierDraft.csv.gz"
        oracle = args.root / "assets" / f"{code}_oracle.json"
        cards, histories, info = draft_histories(path, code, args.rows)
        records = {c["name"]: c for c in json.loads(oracle.read_text())}
        datasets[code] = oracle_features([records[c] for c in cards]), histories
        report_data["inputs"][code] = {**info, "oracle": file_digest(oracle), "cards": cards}
        print(code, info["counts"], flush=True)
    for code in args.sets:
        result = _experiment(args, datasets, code)
        report_data["targets"][code] = result
        atomic_json(args.out / "picks.json", report_data)
        print(code, result["curve"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["transfer"]:
        transfer()
    else:
        main()
