"""
Hands the keepers to other photo apps as star ratings (XMP).

Two rules: an original photo is never modified, and an .xmp file this tool did not
write (Lightroom, Camera Raw, darktable keep edits there) is never touched.
"""

import logging
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

TOOL_MARK = 'x:xmptk="Local AI Culling"'
# RAW formats whose rating apps read from '<name>.xmp' beside the photo. DNG is not here:
# Adobe apps read a DNG's rating from inside the file and ignore a sidecar.
SIDECAR_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".raf", ".rw2", ".orf"}
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
_XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"


def xmp_document(stars: int) -> str:
    return (
        f'<x:xmpmeta xmlns:x="adobe:ns:meta/" {TOOL_MARK}>\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        f'xmp:Rating="{int(stars)}"/>\n'
        " </rdf:RDF>\n</x:xmpmeta>\n"
    )


def _write_atomically(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(data)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _is_ours(sidecar: Path) -> bool:
    try:
        return TOOL_MARK in sidecar.read_text(encoding="utf-8", errors="replace")[:2000]
    except OSError:
        return False


def write_sidecar(photo: Path, stars: int) -> bool:
    """Writes '<name>.xmp' beside a RAW file; False if another app's file is already there."""
    sidecar = photo.with_suffix(".xmp")
    others = [sidecar, photo.with_suffix(".XMP"), photo.with_name(photo.name + ".xmp")]
    if any(p.exists() and not _is_ours(p) for p in others):
        return False
    _write_atomically(sidecar, xmp_document(stars).encode("utf-8"))
    return True


def rate_originals(keepers: Iterable[Path], others: Iterable[Path], stars: int) -> Dict[str, int]:
    """
    Writes sidecars for RAW keepers. A sidecar this tool wrote for a photo that is no
    longer a keeper is set back to 0 stars.
    """
    out = {"rated": 0, "skipped_existing": 0, "not_raw": 0, "missing": 0}
    keepers = list(keepers)
    # RAW files that share a name ('A.ARW', 'A.CR2') share a sidecar; a keeper wins.
    keeper_sidecars = {p.with_suffix(".xmp") for p in keepers}
    for photo in keepers:
        if photo.suffix.lower() not in SIDECAR_EXTENSIONS:
            out["not_raw"] += 1
        elif not photo.exists():
            out["missing"] += 1
        else:
            out["rated" if write_sidecar(photo, stars) else "skipped_existing"] += 1
    for photo in others:
        sidecar = photo.with_suffix(".xmp")
        if (
            photo.suffix.lower() in SIDECAR_EXTENSIONS
            and sidecar not in keeper_sidecars
            and sidecar.exists()
            and _is_ours(sidecar)
        ):
            write_sidecar(photo, 0)
    return out


def _rate_xmp_packet(packet: str, stars: int) -> Optional[str]:
    """The same XMP with its rating replaced or added; None when its layout is unexpected."""
    for pattern in (r'(\bxmp:Rating\s*=\s*")[^"]*(")', r"(\bxmp:Rating\s*=\s*')[^']*(')", r"(<xmp:Rating>)[^<]*(</xmp:Rating>)"):
        new, n = re.subn(pattern, rf"\g<1>{int(stars)}\g<2>", packet, count=1)
        if n:
            return new
    match = re.search(r"<rdf:Description\b", packet)
    if not match:
        return None
    tag = packet[match.start():packet.find(">", match.start())]
    namespace = "" if "xmlns:xmp=" in tag else ' xmlns:xmp="http://ns.adobe.com/xap/1.0/"'
    return packet[:match.end()] + f'{namespace} xmp:Rating="{int(stars)}"' + packet[match.end():]


def jpeg_with_rating(data: bytes, stars: int) -> Optional[bytes]:
    """
    The JPEG with a star rating in its XMP block. Only metadata changes; the compressed
    picture is copied byte for byte. None when the file has no safe place for it.
    """
    if data[:2] != b"\xff\xd8":
        return None
    pos, insert_at = 2, 2
    while pos + 4 <= len(data) and data[pos] == 0xFF and 0xE0 <= data[pos + 1] <= 0xEF:
        size = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        end = pos + 2 + size
        body = data[pos + 4:end]
        if data[pos + 1] == 0xE1 and body.startswith(_XMP_HEADER):
            try:
                rated = _rate_xmp_packet(body[len(_XMP_HEADER):].decode("utf-8"), stars)
            except UnicodeDecodeError:
                rated = None
            segment = _xmp_segment(rated) if rated is not None else None
            return None if segment is None else data[:pos] + segment + data[end:]
        if data[pos + 1] == 0xE0 or (data[pos + 1] == 0xE1 and body.startswith(b"Exif\x00")):
            insert_at = end
        pos = end
    segment = _xmp_segment(xmp_document(stars))
    return data[:insert_at] + segment + data[insert_at:]


def _xmp_segment(packet: str) -> Optional[bytes]:
    body = _XMP_HEADER + packet.encode("utf-8")
    if len(body) + 2 > 0xFFFF:
        return None
    return b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body


def copy_keepers(keepers: Dict[str, Path], folder: Path, stars: int) -> Dict[str, object]:
    """
    Copies keepers ({file name: original}) into folder, rating the copies. Files already
    in the folder are left alone; photos that are no longer keepers are only reported.
    """
    folder.mkdir(parents=True, exist_ok=True)
    out: Dict[str, object] = {"copied": 0, "already_there": 0, "unrated": 0, "missing": 0}
    todo: List[str] = []
    for name, source in keepers.items():
        if (folder / name).exists():
            out["already_there"] += 1
        elif not source.exists():
            out["missing"] += 1
        else:
            todo.append(name)

    needed = sum(keepers[n].stat().st_size for n in todo)
    free = shutil.disk_usage(folder).free
    if needed + 1_000_000_000 > free:
        raise OSError(
            f"Not enough space: the keepers need {needed / 1e9:.1f} GB and {free / 1e9:.1f} GB is free "
            "(1 GB is left spare)."
        )

    for name in todo:
        source, target = keepers[name], folder / name
        suffix = source.suffix.lower()
        if suffix in JPEG_EXTENSIONS:
            data = source.read_bytes()
            rated = jpeg_with_rating(data, stars)
            out["unrated"] += rated is None
            _write_atomically(target, data if rated is None else rated)
            shutil.copystat(source, target)
        else:
            part = target.with_name(target.name + ".part")
            try:
                shutil.copy2(source, part)
                os.replace(part, target)
            finally:
                part.unlink(missing_ok=True)
            if suffix not in SIDECAR_EXTENSIONS or not write_sidecar(target, stars):
                out["unrated"] += 1
        out["copied"] += 1

    out["no_longer_keepers"] = sum(
        1 for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() != ".xmp" and p.name not in keepers
    )
    return out
