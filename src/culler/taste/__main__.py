"""
python -m culler.taste import --output OUT --keeps KEEPS_DIR   add a culled shoot
python -m culler.taste list                                     show what it has learned from
python -m culler.taste forget SHOOT                             remove a shoot (id or name)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from culler.ai.aesthetic import MODEL_ID as VECTORS_MODEL
from culler.dashboard.feedback_server import photo_vectors_by_name
from culler.dashboard.home import shoot_name
from culler.ranking.__main__ import load_pipeline_features
from culler.taste.library import SOURCE_IMPORT, TasteLibrary, match_keeps


def read_session(output_dir: Path) -> dict:
    session_path = output_dir / "session.json"
    if not session_path.exists():
        raise SystemExit(
            f"{session_path} not found. Run main.py on the shoot first, with this folder as --output."
        )
    return json.loads(session_path.read_text(encoding="utf-8"))


def import_shoot(output_dir: Path, keeps_dir: Path, library: TasteLibrary, name: str) -> Tuple[int, int]:
    """Adds a shoot whose keeps are in keeps_dir; returns (photos, keeps that matched a photo)."""
    features = load_pipeline_features(output_dir)
    vectors = photo_vectors_by_name(output_dir)
    shoot_id = library.adopt(read_session(output_dir)["dataset_id"], features, vectors)
    library.add_shoot(shoot_id, name, features, source=SOURCE_IMPORT)
    if vectors:
        library.add_vectors(shoot_id, VECTORS_MODEL, vectors)
    return len(features), library.import_keeps(shoot_id, match_keeps(features["filename"].astype(str), keeps_dir))


def cmd_import(args: argparse.Namespace, library: TasteLibrary) -> int:
    output_dir = Path(args.output)
    keeps_dir = Path(args.keeps)
    if not keeps_dir.is_dir():
        raise SystemExit(f"Keeps folder not found: {keeps_dir}")
    read_session(output_dir)  # a clear message when the shoot has not been analysed
    name = args.name or shoot_name(output_dir)
    photos, matched = import_shoot(output_dir, keeps_dir, library, name)
    keep_files = sum(1 for p in keeps_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    print(f"Added '{name}': {photos} photos, {matched} keeps "
          f"({keep_files} files in {keeps_dir.name}).")
    if matched == 0:
        print("Warning: no keep matched a photo of this shoot. Is it the right keeps folder?")
    elif keep_files > 1.5 * matched:
        print("Note: some files in the keeps folder matched no photo of this shoot "
              "(photos are matched by name without extension).")
    return 0


def cmd_list(args: argparse.Namespace, library: TasteLibrary) -> int:
    shoots = library.shoots()
    print(f"Taste library: {library.path}")
    if not shoots:
        print("  (empty)")
        return 0
    for s in shoots:
        status = "finished" if s.complete or s.decided == s.photos else f"{s.decided} decided"
        print(f"  {s.shoot_id}  {s.name}: {s.photos} photos, {s.keeps} keeps, {status} ({s.source})")
    rows = library.training_rows()
    print(f"Learning from {int(rows['is_keep'].sum())} keeps and "
          f"{int((rows['is_keep'] == 0).sum())} other photos.")
    return 0


def cmd_forget(args: argparse.Namespace, library: TasteLibrary) -> int:
    matches = [s for s in library.shoots() if args.shoot in (s.shoot_id, s.name)]
    if not matches:
        raise SystemExit(f"No shoot with id or name '{args.shoot}'. See: python -m culler.taste list")
    for s in matches:
        library.forget_shoot(s.shoot_id)
        print(f"Removed '{s.name}' ({s.photos} photos) from the taste library.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m culler.taste", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", help="Library folder (default: $CULLER_TASTE_DIR or ~/.local-ai-culling)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_imp = sub.add_parser("import", help="Add a shoot you have already culled")
    p_imp.add_argument("--output", "-o", required=True, help="The shoot's main.py output folder")
    p_imp.add_argument("--keeps", "-k", required=True, help="Folder with the photos you kept")
    p_imp.add_argument("--name", help="Name to show for the shoot (default: its folder name)")
    sub.add_parser("list", help="Show the shoots in the library")
    p_forget = sub.add_parser("forget", help="Remove a shoot from the library")
    p_forget.add_argument("shoot", help="Shoot id or name, as shown by list")
    args = parser.parse_args(argv)

    library = TasteLibrary(Path(args.library) if args.library else None)
    return {"import": cmd_import, "list": cmd_list, "forget": cmd_forget}[args.command](args, library)


if __name__ == "__main__":
    sys.exit(main())
