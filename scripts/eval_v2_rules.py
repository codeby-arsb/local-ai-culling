#!/usr/bin/env python3
"""
Evaluate v2 safe-reject pipeline outputs against a ground-truth keeps folder.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set

import pandas as pd

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".arw",
    ".cr2",
    ".cr3",
    ".nef",
    ".dng",
}


def load_keep_filenames(keeps_dir: Path) -> Set[str]:
    if not keeps_dir.exists() or not keeps_dir.is_dir():
        raise FileNotFoundError(f"Keeps directory not found: {keeps_dir}")
    return {
        p.name
        for p in keeps_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    }


def evaluate_output(output_dir: Path, keeps_dir: Path) -> Dict[str, Any]:
    cls_csv = output_dir / "classification.csv"
    export_csv = output_dir / "final_export.csv"

    if cls_csv.exists():
        df = pd.read_csv(cls_csv)
    elif export_csv.exists():
        df = pd.read_csv(export_csv).rename(
            columns={
                "Filename": "filename",
                "Decision": "classification",
                "Reasons": "classification_reasons",
                "Face Count": "face_count",
            }
        )
    else:
        raise FileNotFoundError(
            f"Neither {cls_csv} nor {export_csv} found in {output_dir}."
        )

    keep_names = load_keep_filenames(keeps_dir)
    df["is_my_keep"] = df["filename"].astype(str).isin(keep_names)

    counts = {
        "REJECT": int((df["classification"] == "REJECT").sum()),
        "REVIEW": int((df["classification"] == "REVIEW").sum()),
        "KEEP": int((df["classification"] == "KEEP").sum()),
    }
    keeps_in = {
        "REJECT": int(((df["classification"] == "REJECT") & df["is_my_keep"]).sum()),
        "REVIEW": int(((df["classification"] == "REVIEW") & df["is_my_keep"]).sum()),
        "KEEP": int(((df["classification"] == "KEEP") & df["is_my_keep"]).sum()),
    }

    reason_counts: Counter[str] = Counter()
    rej_df = df[df["classification"] == "REJECT"]
    if "classification_reasons" in rej_df.columns:
        for raw in rej_df["classification_reasons"].fillna(""):
            for part in str(raw).split("|"):
                cleaned = part.strip()
                if cleaned:
                    reason_counts[cleaned] += 1

    face_summary: Dict[str, Any] = {}
    if "face_count" in df.columns:
        fc = pd.to_numeric(df["face_count"], errors="coerce").fillna(0).astype(int)
        face_summary = {
            "total_photos": int(len(df)),
            "photos_with_face": int((fc > 0).sum()),
            "total_keeps": int(df["is_my_keep"].sum()),
            "keeps_with_face": int(((fc > 0) & df["is_my_keep"]).sum()),
            "total_faces": int(fc.sum()),
        }

    rejected_files: List[Dict[str, Any]] = []
    for _, row in rej_df.iterrows():
        rejected_files.append(
            {
                "filename": str(row["filename"]),
                "is_my_keep": bool(row["is_my_keep"]),
                "reasons": str(row.get("classification_reasons", "")),
            }
        )

    timings: Dict[str, Any] = {}
    timings_path = output_dir / "profiling" / "timings.json"
    if timings_path.exists():
        timings = json.loads(timings_path.read_text(encoding="utf-8"))

    return {
        "output_dir": str(output_dir),
        "keeps_dir": str(keeps_dir),
        "total_photos": int(len(df)),
        "total_keeps_matched": int(df["is_my_keep"].sum()),
        "counts": counts,
        "keeps_in": keeps_in,
        "reason_counts": dict(reason_counts),
        "face_summary": face_summary,
        "rejected_files": rejected_files,
        "timings": timings,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate v2 safe-reject output against photographer keep folder."
    )
    parser.add_argument("--output", "-o", required=True, help="Pipeline output dir")
    parser.add_argument("--keeps", "-k", required=True, help="Photographer keeps dir")
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to save structured evaluation summary JSON",
    )
    args = parser.parse_args(argv)

    summary = evaluate_output(Path(args.output), Path(args.keeps))

    print(f"Output: {summary['output_dir']}")
    print(f"Keeps:  {summary['keeps_dir']}")
    print(
        f"Total photos: {summary['total_photos']} | Matched keeps: {summary['total_keeps_matched']}"
    )
    print(
        f"REJECT: {summary['counts']['REJECT']} (my keeps: {summary['keeps_in']['REJECT']})"
    )
    print(
        f"REVIEW: {summary['counts']['REVIEW']} (my keeps: {summary['keeps_in']['REVIEW']})"
    )
    if summary["counts"]["KEEP"] > 0:
        print(
            f"KEEP:   {summary['counts']['KEEP']} (my keeps: {summary['keeps_in']['KEEP']})"
        )

    print("Reject reason counts:")
    for reason, cnt in sorted(summary["reason_counts"].items()):
        print(f"  {reason}: {cnt}")

    if summary["face_summary"]:
        fs = summary["face_summary"]
        print(
            f"Faces: {fs['photos_with_face']}/{fs['total_photos']} photos with face, "
            f"{fs['keeps_with_face']}/{fs['total_keeps']} keeps with face, "
            f"{fs['total_faces']} total faces"
        )

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
