"""Freeze a versioned Foundations Premier Draft benchmark from local 17Lands CSV.gz files."""

import argparse
from pathlib import Path

from bolt.data import DATA, ROOT, load_cards
from bolt.play_arena import Catalog
from bolt.premier_data import freeze


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft-data", type=Path, default=DATA / "raw/draft_data_public.FDN.PremierDraft.csv.gz")
    ap.add_argument("--game-data", type=Path, default=DATA / "raw/game_data_public.FDN.PremierDraft.csv.gz")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/draft/fdn-v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tables", type=int, default=32, help="development tables to freeze (never opens test)")
    ap.add_argument("--deals", type=int, default=4, help="field opponents per table, played from both starts")
    ap.add_argument("--exclude-test", type=Path, help="newline-separated source draft IDs exposed by earlier runs")
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument("--fixture", action="store_true", help="label synthetic input; ineligible for benchmarking")
    scope.add_argument("--row-limit", type=int, help="cap each CSV; ineligible for benchmarking")
    args = ap.parse_args()
    manifest = freeze(
        args.out,
        args.draft_data,
        args.game_data,
        load_cards(),
        Catalog.engine(),
        seed=args.seed,
        tables=args.tables,
        deals=args.deals,
        scope="fixture" if args.fixture else "benchmark" if args.row_limit is None else "limited-prefix",
        limit=args.row_limit,
        excluded_ids=args.exclude_test.read_text().split() if args.exclude_test else (),
    )
    print(f"{args.out / 'manifest.json'}: {manifest['id']}")
    for split, counts in manifest["counts"]["draft"].items():
        print(
            f"{split}: {counts['complete']:,} complete drafts, {counts['opening_packs']:,} openings, "
            f"{manifest['counts']['field'][split]['retained']:,} Mythic field lists"
        )


if __name__ == "__main__":
    main()
