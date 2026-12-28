"""
Writes keeps.csv into a folder of copied keepers, so the copies are no longer needed to
remember what was kept (rejects.csv when the folder's name ends in "rejects"). Never deletes anything: it says which copies hold nothing that the
shoot folder or the list doesn't have, and which hold something more (such as edits).

python scripts/keeps_to_csv.py path/to/shoot path/to/shoot_my_keeps
"""

import argparse
import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIDECARS = {".xmp"}
JPEG = {".jpg", ".jpeg"}
# What Lightroom writes for a photo nobody edited. RawFileName only repeats the name.
NOT_AN_EDIT = {"CropTop": "0", "CropLeft": "0", "CropBottom": "1", "CropRight": "1", "CropAngle": "0",
               "CropConstrainToWarp": "0", "CropConstrainToUnitSquare": "1", "RawFileName": None}


def _files(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".") and p.name not in ("keeps.csv", "rejects.csv"))


def _picture(data: bytes) -> bytes:
    """A JPEG without its metadata blocks; other files as they are."""
    if data[:2] != b"\xff\xd8":
        return data
    at, parts = 2, []
    while data[at] == 0xFF and data[at + 1] != 0xDA:
        size = 2 + int.from_bytes(data[at + 2:at + 4], "big")
        if not (0xE0 <= data[at + 1] <= 0xEF or data[at + 1] == 0xFE):
            parts.append(data[at:at + size])
        at += size
    return b"".join(parts) + data[at:data.find(b"\xff\xd9", at)]


def _settings(data: bytes):
    text = data[:3_000_000].decode("latin1")
    found = dict(re.findall(r'crs:(\w+)="([^"]*)"', text))
    found.update({k: "block" for k in re.findall(r"<crs:(\w+)>", text)})
    return found


def _stars(data: bytes) -> str:
    found = re.search(rb'xmp:Rating(?:="|>)(-?\d)', data[:3_000_000])
    return found[1].decode() if found else ""


def compare(copy: Path, originals) -> dict:
    """What the list says about one copy, and why it should stay ('' when it need not)."""
    data = copy.read_bytes()
    row = {"filename": copy.name, "original": "", "stars": _stars(data), "keep_copy_because": ""}
    same_name = originals.get(copy.name.lower())
    if same_name is None:
        row["keep_copy_because"] = "no original with this name"
        return row
    row["filename"], row["original"] = same_name.name, str(same_name)
    before = same_name.read_bytes()
    # Only JPEGs carry changed metadata inside; anything else must be the very same file.
    if (_picture(data) != _picture(before)) if copy.suffix.lower() in JPEG else data != before:
        row["keep_copy_because"] = "the picture differs from the original"
        return row
    old = _settings(before)
    changed = {k: v for k, v in _settings(data).items() if old.get(k) != v}
    if any(k not in NOT_AN_EDIT or NOT_AN_EDIT[k] not in (None, v) for k, v in changed.items()):
        row["keep_copy_because"] = "holds Lightroom edits the original doesn't have"
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("shoot", type=Path)
    parser.add_argument("keeps", type=Path)
    args = parser.parse_args(argv)
    for folder in (args.shoot, args.keeps):
        if not folder.is_dir():
            raise SystemExit(f"Folder not found: {folder}")
    kind = "rejects" if args.keeps.name.lower().endswith("rejects") else "keeps"
    target = args.keeps / f"{kind}.csv"
    if target.exists():
        raise SystemExit(f"{target} is already there; it was left as it is.")
    originals = {}
    for p in _files(args.shoot):
        if p.name.lower() in originals:
            raise SystemExit(f"Two photos in the shoot are called {p.name}, so a list of names would be unclear.")
        originals[p.name.lower()] = p
    found = _files(args.keeps)
    others = [p for p in found if p.suffix.lower() in SIDECARS | {".acr"}]
    photos = [p for p in found if p not in others]
    if not photos:
        raise SystemExit("There are no photos in that folder.")
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda p: compare(p, originals), photos))
    sidecar_stars = {p.stem.lower(): _stars(p.read_bytes()) for p in others if p.suffix.lower() == ".xmp"}
    for row in rows:
        # A RAW file carries the camera's own rating (0); the .xmp beside it has the photographer's.
        row["stars"] = sidecar_stars.get(Path(row["filename"]).stem.lower()) or row["stars"]
        if row["original"]:
            row["original"] = Path(row["original"]).relative_to(args.shoot).as_posix()
    with open(target, "x", newline="", encoding="utf-8-sig") as f:  # -sig: Excel reads accents correctly
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stay = [r for r in rows if r["keep_copy_because"]]
    print(f"{args.keeps.name}: {len(rows)} {kind} listed; {len(rows) - len(stay)} copies hold nothing extra, "
          f"{len(stay)} should stay; {len(others)} other files not looked into.")
    for why in sorted({r["keep_copy_because"] for r in stay}):
        print(f"  {sum(r['keep_copy_because'] == why for r in stay)}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
