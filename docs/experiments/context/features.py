"""
Turns the found things into a few plain numbers per photo: how visible the subject is,
and what competes with it. Also gives the reasons a person would read.
"""

import numpy as np

FEATURES = ["has_subject", "subject_area", "face_area", "subject_faces", "off_centre", "cut_off",
            "subject_sharp", "subject_light", "group", "others", "others_area", "edge_people",
            "things", "things_area", "things_near", "covered"]


def overlap(a, b):
    """Share of box a that lies inside box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def split(row):
    """(subject people, other people, things). The subject is the large, central, sharp person."""
    people = [f for f in row["found"] if f["label"] == "person"]
    if not people:
        return [], [], [f for f in row["found"] if f["label"] not in ("person", "face")]

    def weight(p):
        cx, cy = (p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2
        return np.sqrt(p["area"]) * (1.3 - np.hypot(cx - .5, cy - .5)) * (.5 + min(p["sharp"] / (row["sharp"] + 1), 2))

    best = max(people, key=weight)
    subject = [p for p in people if p["area"] >= .35 * best["area"] and p["sharp"] >= .4 * best["sharp"]]
    others = [p for p in people if p not in subject]
    # Something mostly inside the subject's own box (a bag, a phone) belongs to them.
    things = [f for f in row["found"] if f["label"] not in ("person", "face")
              and not any(overlap(f["box"], s["box"]) > .7 for s in subject)]
    return subject, others, things


def photo_features(row):
    subject, others, things = split(row)
    f = dict.fromkeys(FEATURES, 0.0)
    f["others"], f["others_area"] = len(others), sum(p["area"] for p in others)
    f["things"], f["things_area"] = len(things), sum(t["area"] for t in things)
    f["edge_people"] = sum(p["box"][0] < .01 or p["box"][2] > .99 for p in others)
    if not subject:
        return f
    faces = [x for x in row["found"] if x["label"] == "face"]
    seen = [max((x["area"] for x in faces if overlap(x["box"], s["box"]) > .7), default=0) for s in subject]
    main = max(subject, key=lambda s: s["area"])
    b = main["box"]
    grown = [b[0] - .08, b[1] - .08, b[2] + .08, b[3] + .08]
    f.update(
        has_subject=1.0, subject_area=np.sqrt(sum(s["area"] for s in subject)), face_area=np.sqrt(np.mean(seen)),
        subject_faces=float(np.mean([v > 0 for v in seen])), off_centre=abs((b[0] + b[2]) / 2 - .5),
        cut_off=float(b[0] < .005 or b[2] > .995 or b[1] < .005),
        subject_sharp=np.log((main["sharp"] + 1) / (row["sharp"] + 1)), subject_light=(main["light"] - row["light"]) / 255,
        group=np.log1p(len(subject)), things_near=sum(overlap(t["box"], grown) > .2 for t in things),
        covered=max((overlap(b, t["box"]) for t in things if t["area"] < main["area"]), default=0),
    )
    return f


def reasons(row):
    """What to tell the photographer, most useful first. Notes only: nothing is rejected."""
    subject, others, things = split(row)
    f = photo_features(row)
    notes = []
    if subject and not f["subject_faces"]:
        notes.append("face not visible")
    if f["cut_off"]:
        notes.append("subject cut off at the edge")
    if f["edge_people"]:
        notes.append("someone cut off at the edge")
    elif others:
        notes.append(f"{len(others)} other {'person' if len(others) == 1 else 'people'} in the background")
    for t in sorted(things, key=lambda t: -t["area"])[:2]:
        if t["area"] > .002:
            notes.append(f"{t['label']} in the frame")
    return notes
