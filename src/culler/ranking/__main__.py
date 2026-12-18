import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from culler.ranking.personalize import (
    AESTHETIC_FEATURE,
    FEATURE_NAMES,
    rank_photos,
    relative_to_shoot,
)


def _read_metadata(output_dir: Path, filename: str) -> dict:
    path = output_dir / ".internal" / "metadata" / f"{filename}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_pipeline_features(output_dir: Path) -> pd.DataFrame:
    """
    Loads per-photo ranking features and classifications from a v2 pipeline output dir.
    Prefers classification.csv (from --profile), falling back to final_export.csv + metadata JSON.
    The optional aesthetic score always comes from the metadata JSON.
    """
    cls_csv = output_dir / "classification.csv"
    if cls_csv.exists():
        df = pd.read_csv(cls_csv, dtype={"duplicate_group_id": str})
        required = {"filename", "classification", *FEATURE_NAMES}
        if required.issubset(df.columns):
            if "duplicate_group_id" not in df.columns:
                df["duplicate_group_id"] = ""
            df["duplicate_group_id"] = df["duplicate_group_id"].fillna("")
            df[AESTHETIC_FEATURE] = relative_to_shoot(
                [_read_metadata(output_dir, str(fn)).get("aesthetic_score") for fn in df["filename"]]
            ).to_numpy()
            return df

    export_csv = output_dir / "final_export.csv"
    if not export_csv.exists():
        raise FileNotFoundError(
            f"Neither {cls_csv} nor {export_csv} found in {output_dir}."
        )

    exp_df = pd.read_csv(export_csv, dtype={"Duplicate Group": str})
    rows = []
    aesthetic = []
    for _, r in exp_df.iterrows():
        fn = str(r["Filename"])
        meta = _read_metadata(output_dir, fn)
        aesthetic.append(meta.get("aesthetic_score"))
        row = {
            "filename": fn,
            "classification": str(r["Decision"]),
            "duplicate_group_id": ""
            if pd.isna(r.get("Duplicate Group"))
            else str(r.get("Duplicate Group")),
        }
        for col in FEATURE_NAMES:
            if col == "has_face":
                row[col] = 1 if meta.get("has_face", False) else 0
            else:
                row[col] = meta.get(col)
        rows.append(row)
    df = pd.DataFrame(rows)
    df[AESTHETIC_FEATURE] = relative_to_shoot(aesthetic).to_numpy()
    return df


def load_picks_file(picks_path: Path) -> List[str]:
    if not picks_path.exists():
        raise FileNotFoundError(f"Picks file not found: {picks_path}")
    picks = []
    for line in picks_path.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if name and not name.startswith("#"):
            picks.append(name)
    return picks


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m culler.ranking",
        description="Rank REVIEW photos by similarity to photographer picks.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Pipeline output directory containing features and classifications",
    )
    parser.add_argument(
        "--picks",
        "-p",
        required=True,
        help="Text file with one picked filename per line",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (defaults to <output>/ranking.csv)",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output)
    picks_path = Path(args.picks)
    out_path = Path(args.out) if args.out else (output_dir / "ranking.csv")

    features_df = load_pipeline_features(output_dir)
    picks = load_picks_file(picks_path)

    ranked_df, top_weights = rank_photos(
        features_df,
        picks=picks,
        burst_ids=features_df.get("duplicate_group_id"),
        min_picks=8,
    )

    cls_map = dict(
        zip(
            features_df["filename"].astype(str),
            features_df["classification"].astype(str),
        )
    )
    ranked_df["classification"] = ranked_df["filename"].map(cls_map)
    ranked_df = ranked_df[
        ["filename", "rank", "score", "classification", "in_pick_burst"]
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranked_df.to_csv(out_path, index=False)

    print(f"Wrote {len(ranked_df)} rows to {out_path}")
    print("Top weights driving this ranking:")
    for w_desc in top_weights:
        print(f"  - {w_desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
