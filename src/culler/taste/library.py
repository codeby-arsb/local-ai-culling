"""
The taste library: one local file that remembers the photographer's decisions from
every shoot, so ranking can learn from earlier shoots instead of starting from zero.

It stores, per photo: the shoot it belongs to, the filename, the burst label, the
numbers ranking uses (personalize.LIBRARY_FEATURES) and the photographer's latest
decision, and optionally the aesthetic model's description of the photo (768
numbers). It never stores photos, previews or file paths.

Location: $CULLER_TASTE_DIR, else ~/.local-ai-culling (file taste.db).
"""

import csv
import json
import logging
import os
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from culler.ranking.personalize import LIBRARY_FEATURES

logger = logging.getLogger(__name__)

LIBRARY_FILENAME = "taste.db"

# Decisions as the dashboard records them. A photo counts as a keep only with KEEP.
KEEP = "KEEP"
NOT_KEPT = "NOT_KEPT"  # set by importing a keeps folder: everything else in the shoot
EXPLICIT_NO = {"REJECT"}  # counts as "not a keep" even while a shoot is unfinished
IGNORED = {"SKIPPED"}
UNDONE = "UNDONE"  # takes back a decision: the photo counts as undecided again

SOURCE_DASHBOARD = "dashboard"
SOURCE_IMPORT = "import"
SAME_FACE_NUMBERS = ("smile_mean", "blink_max", "jaw_open_mean")  # tell photos with equal names apart
# Tested on real shoots: the same photo at another size scored at least 0.949, photos of
# different shoots at most 0.855.
SAME_LOOK = 0.93

_SCHEMA = """
CREATE TABLE IF NOT EXISTS shoots (
    shoot_id   TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    source     TEXT NOT NULL,
    complete   INTEGER NOT NULL DEFAULT 0,
    added_at   TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS photos (
    shoot_id   TEXT NOT NULL REFERENCES shoots(shoot_id) ON DELETE CASCADE,
    filename   TEXT NOT NULL,
    burst      TEXT NOT NULL DEFAULT '',
    features   TEXT NOT NULL,
    decision   TEXT,
    decided_at TEXT,
    PRIMARY KEY (shoot_id, filename)
);
CREATE TABLE IF NOT EXISTS vectors (
    shoot_id   TEXT NOT NULL,
    filename   TEXT NOT NULL,
    model      TEXT NOT NULL,
    vector     BLOB NOT NULL,  -- float16
    PRIMARY KEY (shoot_id, filename, model),
    FOREIGN KEY (shoot_id, filename) REFERENCES photos(shoot_id, filename) ON DELETE CASCADE
);
"""


def default_library_dir() -> Path:
    env = os.environ.get("CULLER_TASTE_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local-ai-culling"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _feature_json(row: pd.Series) -> str:
    out: Dict[str, Optional[float]] = {}
    for name in LIBRARY_FEATURES:
        v = row.get(name)
        if name == "has_face":
            out[name] = 1.0 if v in (True, 1, 1.0, "true", "True", "1") else 0.0
        elif v is None or pd.isna(v):
            out[name] = None
        else:
            out[name] = float(v)
    return json.dumps(out)


@dataclass
class ShootSummary:
    shoot_id: str
    name: str
    source: str
    complete: bool
    photos: int
    keeps: int
    decided: int


class TasteLibrary:
    def __init__(self, directory: Optional[Path] = None):
        self.directory = Path(directory) if directory else default_library_dir()
        self.path = self.directory / LIBRARY_FILENAME

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.directory.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(_SCHEMA)
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- writing -------------------------------------------------------------

    def add_shoot(
        self,
        shoot_id: str,
        name: str,
        features_df: pd.DataFrame,
        source: str = SOURCE_DASHBOARD,
    ) -> int:
        """
        Registers a shoot and the features of every photo in it. Running it again
        refreshes the features and keeps any decisions already recorded.
        """
        now = _now()
        rows = [
            (
                shoot_id,
                str(r["filename"]),
                "" if pd.isna(r.get("duplicate_group_id")) else str(r.get("duplicate_group_id") or ""),
                _feature_json(r),
            )
            for _, r in features_df.iterrows()
        ]
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO shoots (shoot_id, name, source, added_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(shoot_id) DO UPDATE SET name = excluded.name,
                       updated_at = excluded.updated_at""",
                (shoot_id, name, source, now, now),
            )
            conn.executemany(
                """INSERT INTO photos (shoot_id, filename, burst, features)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(shoot_id, filename) DO UPDATE SET
                       burst = excluded.burst, features = excluded.features""",
                rows,
            )
        return len(rows)

    def record_decisions(self, shoot_id: str, decisions: Dict[str, str]) -> int:
        """Stores the latest decision for each filename; unknown filenames are ignored."""
        now = _now()
        with self._connect() as conn:
            cur = conn.executemany(
                """UPDATE photos SET decision = ?, decided_at = ?
                   WHERE shoot_id = ? AND filename = ?""",
                [
                    (None, None, shoot_id, fn) if str(d).strip().upper() == UNDONE
                    else (str(d).strip().upper(), now, shoot_id, fn)
                    for fn, d in decisions.items()
                ],
            )
            conn.execute("UPDATE shoots SET updated_at = ? WHERE shoot_id = ?", (now, shoot_id))
            return cur.rowcount

    def import_keeps(self, shoot_id: str, keep_filenames: Iterable[str]) -> int:
        """
        Marks a finished shoot: the given photos are keeps, every other photo is
        NOT_KEPT. Returns how many keeps matched a photo of the shoot.
        """
        keeps = set(keep_filenames)
        now = _now()
        with self._connect() as conn:
            names = [r[0] for r in conn.execute(
                "SELECT filename FROM photos WHERE shoot_id = ?", (shoot_id,)
            )]
            conn.executemany(
                "UPDATE photos SET decision = ?, decided_at = ? WHERE shoot_id = ? AND filename = ?",
                [(KEEP if fn in keeps else NOT_KEPT, now, shoot_id, fn) for fn in names],
            )
            conn.execute(
                "UPDATE shoots SET complete = 1, source = ?, updated_at = ? WHERE shoot_id = ?",
                (SOURCE_IMPORT, now, shoot_id),
            )
        return sum(1 for fn in names if fn in keeps)

    def forget_shoot(self, shoot_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM shoots WHERE shoot_id = ?", (shoot_id,))
            return cur.rowcount > 0

    # --- reading -------------------------------------------------------------

    def shoots(self) -> List[ShootSummary]:
        if not self.path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT s.shoot_id, s.name, s.source, s.complete, COUNT(p.filename),
                          SUM(p.decision = 'KEEP'), SUM(p.decision IS NOT NULL)
                   FROM shoots s LEFT JOIN photos p ON p.shoot_id = s.shoot_id
                   GROUP BY s.shoot_id ORDER BY s.added_at"""
            ).fetchall()
        return [
            ShootSummary(sid, name, src, bool(done), int(n or 0), int(k or 0), int(d or 0))
            for sid, name, src, done, n, k, d in rows
        ]

    def same_photos(
        self, features_df: pd.DataFrame, vectors: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Tuple[float, float]]:
        """
        {shoot: (share of these photos it holds, share of its photos found here)} for shoots
        with some of the same photos. The same name is not enough, because cameras reuse
        names: the face numbers must match too, or what the photos show (vectors), which
        also recognises smaller exports of the same photos.
        """
        here = {str(r["filename"]): json.loads(_feature_json(r)) for _, r in features_df.iterrows()}
        if not here or not self.path.exists():
            return {}
        with self._connect() as conn:
            rows = conn.execute("SELECT shoot_id, filename, features FROM photos").fetchall()
            stored = conn.execute("SELECT shoot_id, filename, vector FROM vectors").fetchall() if vectors else []
        alike = {}
        for shoot_id, filename, blob in stored:
            if filename in here and filename in vectors:
                a, b = np.asarray(vectors[filename], dtype=float), np.frombuffer(blob, dtype=np.float16).astype(float)
                alike[shoot_id, filename] = bool(a @ b > SAME_LOOK * np.linalg.norm(a) * np.linalg.norm(b))
        sizes, shared, compared, matched = Counter(), Counter(), Counter(), Counter()
        for shoot_id, filename, features in rows:
            sizes[shoot_id] += 1
            if filename not in here:
                continue
            shared[shoot_id] += 1
            ours, theirs = here[filename], json.loads(features)
            pairs = [(ours.get(k), theirs.get(k)) for k in SAME_FACE_NUMBERS]
            faced = all(a is not None and b is not None for a, b in pairs)
            if faced or (shoot_id, filename) in alike:
                compared[shoot_id] += 1
                matched[shoot_id] += alike.get((shoot_id, filename), False) or (
                    faced and all(abs(a - b) < 0.01 for a, b in pairs))
        return {
            s: (shared[s] / len(here), shared[s] / sizes[s])
            for s, n in matched.items() if n >= 5 and n >= 0.8 * compared[s]
        }

    def adopt(self, shoot_id: str, features_df: pd.DataFrame, vectors: Optional[Dict[str, np.ndarray]] = None) -> str:
        """
        The id to file this shoot under. A shoot's id depends on its folder's name, so after
        renaming the folder it is found again by its photos, and never counted twice.
        """
        twins = {s for s, (a, b) in self.same_photos(features_df, vectors).items() if min(a, b) >= 0.9} - {shoot_id}
        known = {s.shoot_id: s for s in self.shoots()}
        taught = [s for s in sorted(twins) if known[s].source == SOURCE_IMPORT]
        own = known.get(shoot_id)
        if own is not None and (own.source == SOURCE_IMPORT or not taught):
            return shoot_id
        if own is not None:
            self.forget_shoot(shoot_id)  # single choices, while the twin knows every keep
        return (taught or sorted(twins) or [shoot_id])[0]

    def training_rows(self, exclude_shoot: Union[str, Iterable[str], None] = None) -> pd.DataFrame:
        """
        Labelled photos from earlier shoots: columns LIBRARY_FEATURES + is_keep + shoot_id.

        A finished shoot (imported from a keeps folder, or every photo decided in the
        dashboard) contributes every photo: keeps as 1, everything else as 0. An
        unfinished shoot contributes only its explicit KEEP (1) and REJECT (0)
        decisions, because its undecided photos may still contain keepers.
        """
        columns = [*LIBRARY_FEATURES, "is_keep", "shoot_id", "filename"]
        if not self.path.exists():
            return pd.DataFrame(columns=columns)
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT p.shoot_id, p.filename, p.features, p.decision,
                          s.complete OR NOT EXISTS (
                              SELECT 1 FROM photos q WHERE q.shoot_id = p.shoot_id
                              AND (q.decision IS NULL OR q.decision = 'SKIPPED'))
                   FROM photos p JOIN shoots s ON s.shoot_id = p.shoot_id"""
            ).fetchall()
        left_out = {exclude_shoot} if isinstance(exclude_shoot, str) else set(exclude_shoot or ())
        rows = [r for r in rows if r[0] not in left_out]
        records = []
        for shoot_id, filename, features, decision, finished in rows:
            if decision in IGNORED:
                continue
            if decision == KEEP:
                label = 1
            elif finished or decision in EXPLICIT_NO:
                label = 0
            else:
                continue
            rec = json.loads(features)
            rec["is_keep"] = label
            rec["shoot_id"] = shoot_id
            rec["filename"] = filename
            records.append(rec)
        return pd.DataFrame(records, columns=columns)

    def add_vectors(self, shoot_id: str, model: str, vectors: Dict[str, np.ndarray]) -> int:
        """Stores photo descriptions for photos of a shoot already added."""
        rows = [(shoot_id, fn, model, np.asarray(v, dtype=np.float16).tobytes()) for fn, v in vectors.items()]
        with self._connect() as conn:
            known = {r[0] for r in conn.execute("SELECT filename FROM photos WHERE shoot_id = ?", (shoot_id,))}
            rows = [r for r in rows if r[1] in known]
            conn.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)", rows)
        return len(rows)

    def training_vectors(
        self, model: str, exclude_shoot: Union[str, Iterable[str], None] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vectors, is_keep, shoot ids) for the labelled photos of training_rows that have one."""
        rows = self.training_rows(exclude_shoot=exclude_shoot)
        if rows.empty:
            return np.zeros((0, 0)), np.zeros(0, dtype=int), np.zeros(0, dtype=object)
        with self._connect() as conn:
            stored = {
                (s, f): np.frombuffer(v, dtype=np.float16)
                for s, f, v in conn.execute(
                    "SELECT shoot_id, filename, vector FROM vectors WHERE model = ?", (model,)
                )
            }
        keys = list(zip(rows["shoot_id"], rows["filename"]))
        have = [k in stored for k in keys]
        rows = rows[have]
        if rows.empty:
            return np.zeros((0, 0)), np.zeros(0, dtype=int), np.zeros(0, dtype=object)
        vectors = np.stack([stored[k] for k, h in zip(keys, have) if h]).astype(np.float32)
        return vectors, rows["is_keep"].astype(int).to_numpy(), rows["shoot_id"].to_numpy()


KEEPS_LIST = "keeps.csv"  # stands in for the copies: one row per keeper, with a filename column


def keep_names(keeps_dir: Path) -> Set[str]:
    """Names without extension, in lower case, of the photos in a keeps folder and in its keeps.csv."""
    names = set()
    for p in Path(keeps_dir).rglob("*"):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.name.lower() != KEEPS_LIST:
            names.add(p.stem.lower())
            continue
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = (row.get("filename") or "").strip()
                if name:
                    names.add(Path(name).stem.lower())
    return names


def match_keeps(filenames: Iterable[str], keeps_dir: Path) -> List[str]:
    """
    Filenames whose name without extension matches a file in keeps_dir (any
    subfolder, case-insensitive) or its keeps.csv, so a JPEG export of a RAW keep
    still matches.
    """
    keep_stems = keep_names(keeps_dir)
    return [fn for fn in filenames if Path(str(fn)).stem.lower() in keep_stems]
