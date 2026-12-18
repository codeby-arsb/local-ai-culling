import inspect
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES: List[str] = [
    "smile_mean",
    "blink_max",
    "jaw_open_mean",
    "eye_squint_mean",
    "gaze_offset_mean",
    "brow_raise_mean",
    "has_face",
]

# Optional extra input: the aesthetic score (culler.ai.aesthetic) relative to the rest
# of its own shoot, so a dark stage event and a sunny portrait shoot are comparable.
# Used only when the shoot being ranked has it.
AESTHETIC_FEATURE = "aesthetic_rel"
LIBRARY_FEATURES: List[str] = [*FEATURE_NAMES, AESTHETIC_FEATURE]

FEATURE_PLAIN_LABELS: Dict[str, Tuple[str, str]] = {
    "smile_mean": ("more smiling", "less smiling"),
    "blink_max": ("more blinking", "less blinking"),
    "jaw_open_mean": ("more open mouth", "less open mouth"),
    "eye_squint_mean": ("more eye squint", "less eye squint"),
    "gaze_offset_mean": ("more looking away", "more looking at camera"),
    "brow_raise_mean": ("more raised eyebrows", "fewer raised eyebrows"),
    "has_face": ("face present", "no face"),
    AESTHETIC_FEATURE: ("better-looking photo overall", "plainer-looking photo overall"),
}


def relative_to_shoot(scores: Any) -> pd.Series:
    """Z-scores over one whole shoot; missing stays missing, no spread gives 0."""
    s = pd.to_numeric(pd.Series(scores), errors="coerce").astype(float)
    spread = s.std()
    if pd.isna(spread) or spread == 0:
        return s * 0.0
    return (s - s.mean()) / spread


def make_logistic_regression(c: float, **kwargs) -> LogisticRegression:
    """
    L2 logistic regression with inverse regularisation strength c. scikit-learn 1.10
    renamed C to alpha (alpha = 1 / C, same model) and will drop C in 1.14, so the
    setting is passed under whichever name the installed version expects.
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / float(c), **kwargs)
    return LogisticRegression(C=float(c), **kwargs)


def _to_feature_matrix(X: Any, feature_names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        missing = [c for c in feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        df_sub = X[list(feature_names)].copy()
        if "has_face" in df_sub.columns:
            df_sub["has_face"] = df_sub["has_face"].apply(
                lambda v: 1.0 if v in (True, 1, 1.0, "true", "True", "yes", "1") else (0.0 if pd.notna(v) else np.nan)
            )
        return df_sub.astype(float).to_numpy(dtype=np.float64)

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Expected 2D array with {len(feature_names)} feature columns, got shape {arr.shape}"
        )
    return arr


@dataclass
class RankingModel:
    """Personalized logistic regression model over facial/expression summary features."""

    imputer: SimpleImputer
    scaler: StandardScaler
    classifier: LogisticRegression
    feature_names: Tuple[str, ...]
    imputation_values: Dict[str, float]

    def score(self, X: Any) -> np.ndarray:
        """Predicts probability [0, 1] that each photo resembles the photographer's picks."""
        mat = _to_feature_matrix(X, self.feature_names)
        mat_imp = self.imputer.transform(mat)
        mat_scaled = self.scaler.transform(mat_imp)
        return self.classifier.predict_proba(mat_scaled)[:, 1]

    def weights(self) -> Dict[str, float]:
        """Returns mapping from feature name to standardized logistic regression weight."""
        coefs = self.classifier.coef_[0]
        return {name: float(w) for name, w in zip(self.feature_names, coefs)}


def fit_model(
    X_train: Any,
    y_train: Sequence[int],
    feature_names: Sequence[str] = FEATURE_NAMES,
    c: float = 0.1,
    random_state: int = 0,
) -> RankingModel:
    """
    Fits median imputer -> StandardScaler -> balanced L2 LogisticRegression on training data.
    Pure function with no file I/O.
    """
    mat = _to_feature_matrix(X_train, feature_names)
    y = np.asarray(y_train, dtype=int)
    if len(y) != mat.shape[0]:
        raise ValueError("X_train and y_train must have the same number of rows.")
    if len(np.unique(y)) < 2:
        raise ValueError("y_train must contain both positive (1) and negative (0) examples.")

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    mat_imp = imputer.fit_transform(mat)

    scaler = StandardScaler()
    mat_scaled = scaler.fit_transform(mat_imp)

    clf = make_logistic_regression(
        float(c),
        l1_ratio=0.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=int(random_state),
    )
    clf.fit(mat_scaled, y)

    imp_vals = {
        name: float(val) for name, val in zip(feature_names, imputer.statistics_)
    }
    return RankingModel(
        imputer=imputer,
        scaler=scaler,
        classifier=clf,
        feature_names=tuple(feature_names),
        imputation_values=imp_vals,
    )


def format_top_weights(weights: Dict[str, float], top_k: int = 3) -> List[str]:
    """Formats the top_k largest-magnitude standardized weights in plain words."""
    sorted_items = sorted(
        weights.items(), key=lambda kv: (-abs(kv[1]), kv[0])
    )[:top_k]
    out: List[str] = []
    for name, w in sorted_items:
        pos_phrase, neg_phrase = FEATURE_PLAIN_LABELS.get(
            name, (f"higher {name}", f"lower {name}")
        )
        phrase = pos_phrase if w >= 0 else neg_phrase
        out.append(f"{phrase} ({w:+.3f})")
    return out


def _normalize_burst_series(
    features_df: pd.DataFrame, burst_ids: Any
) -> pd.Series:
    if burst_ids is None:
        if "duplicate_group_id" in features_df.columns:
            raw = features_df["duplicate_group_id"]
        else:
            raw = pd.Series([""] * len(features_df), index=features_df.index)
    elif isinstance(burst_ids, dict):
        raw = features_df["filename"].map(lambda fn: burst_ids.get(fn, ""))
    else:
        raw = pd.Series(list(burst_ids), index=features_df.index)
        if len(raw) != len(features_df):
            raise ValueError("burst_ids length must match features_df length.")

    return raw.apply(
        lambda v: "" if pd.isna(v) or str(v).strip() in ("", "nan", "None") else str(v).strip()
    )


MIN_BACKGROUND_KEEPS = 20


def has_enough_background(background: Optional[pd.DataFrame]) -> bool:
    """True when earlier shoots hold at least MIN_BACKGROUND_KEEPS keeps and as many non-keeps."""
    if background is None or background.empty or "is_keep" not in background.columns:
        return False
    keeps = int(background["is_keep"].astype(int).sum())
    return keeps >= MIN_BACKGROUND_KEEPS and len(background) - keeps >= MIN_BACKGROUND_KEEPS


def rank_photos(
    features_df: pd.DataFrame,
    picks: Iterable[str],
    burst_ids: Any = None,
    min_picks: int = 8,
    background: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Trains a personalized logistic regression ranker from picked filenames and scores all photos.
    Excludes burst-mates of picks from training negatives (marking them in_pick_burst=True).

    background: labelled photos from earlier shoots (FEATURE_NAMES + is_keep), e.g.
    TasteLibrary.training_rows(). When it holds at least MIN_BACKGROUND_KEEPS keeps and
    as many non-keeps, it is added to the training data and min_picks no longer
    applies; with no picks at all, the ranking comes from earlier shoots alone.

    features_df may also hold AESTHETIC_FEATURE; it is used when any photo has a value.

    Returns (ranked_df, top_weights_plain) where ranked_df has columns:
      filename, score, rank (1 = highest scoring non-pick; NA for picks), in_pick_burst
    """
    if "filename" not in features_df.columns:
        raise ValueError("features_df must contain a 'filename' column.")

    df = features_df.reset_index(drop=True).copy()
    all_filenames = df["filename"].astype(str).tolist()
    filename_set = set(all_filenames)

    clean_picks: List[str] = []
    seen_picks = set()
    for p in picks:
        name = str(p).strip()
        if not name or name in seen_picks:
            continue
        seen_picks.add(name)
        clean_picks.append(name)

    missing_picks = [p for p in clean_picks if p not in filename_set]
    if missing_picks:
        raise ValueError(
            f"Picked filename(s) not found in dataset: {missing_picks}"
        )

    use_background = has_enough_background(background)
    if not use_background and len(clean_picks) < min_picks:
        raise ValueError(
            f"At least {min_picks} picks are required (received {len(clean_picks)})."
        )

    burst_series = _normalize_burst_series(df, burst_ids)
    is_pick = df["filename"].astype(str).isin(seen_picks).to_numpy()

    pick_burst_ids = {
        bid for bid, picked in zip(burst_series.tolist(), is_pick) if picked and bid != ""
    }
    in_pick_burst = (~is_pick) & burst_series.isin(pick_burst_ids).to_numpy()

    feature_names = list(FEATURE_NAMES)
    if AESTHETIC_FEATURE in df.columns and df[AESTHETIC_FEATURE].notna().any():
        feature_names.append(AESTHETIC_FEATURE)
    X_all = _to_feature_matrix(df, feature_names)
    if clean_picks:
        train_mask = is_pick | ((~is_pick) & (~in_pick_burst))
    else:
        # Nothing picked in this shoot yet: its photos say nothing about taste.
        train_mask = np.zeros(len(df), dtype=bool)
    X_train = X_all[train_mask]
    y_train = is_pick[train_mask].astype(int)
    if use_background:
        # Shoots added to the library without an aesthetic score count as average (median).
        if AESTHETIC_FEATURE not in background.columns:
            background = background.assign(**{AESTHETIC_FEATURE: np.nan})
        X_train = np.vstack([X_train, _to_feature_matrix(background, feature_names)])
        y_train = np.concatenate([y_train, background["is_keep"].astype(int).to_numpy()])

    n_negatives = int(np.sum(y_train == 0))
    if n_negatives < 20:
        raise ValueError(
            f"At least 20 non-burst-mate negative photos are required for training (got {n_negatives})."
        )

    model = fit_model(X_train, y_train, feature_names=feature_names, c=0.1, random_state=0)
    scores = model.score(X_all)

    # Rank REVIEW non-picks descending by score; REJECT photos keep scores but get empty rank
    if "classification" in df.columns:
        cls_vals = df["classification"].astype(str).to_numpy()
        is_reject = cls_vals == "REJECT"
        is_review = cls_vals == "REVIEW"
        is_rankable = (~is_pick) & is_review
    else:
        is_reject = np.zeros(len(df), dtype=bool)
        is_rankable = ~is_pick

    rankable_indices = np.where(is_rankable)[0]
    sorted_rankable = sorted(
        rankable_indices, key=lambda idx: (-float(scores[idx]), int(idx))
    )

    ranks = pd.Series([pd.NA] * len(df), dtype="Int64")
    for rank_num, idx in enumerate(sorted_rankable, start=1):
        ranks.iloc[int(idx)] = rank_num

    result = pd.DataFrame(
        {
            "filename": df["filename"].astype(str),
            "score": np.round(scores.astype(float), 6),
            "rank": ranks,
            "in_pick_burst": in_pick_burst.astype(bool),
        }
    )

    # Order output: REVIEW (ranked non-picks 1..M, then any unranked picks) first, then REJECT
    tier = np.where(is_reject, 2, np.where(is_pick, 1, 0))
    result["_tier"] = tier
    result["_score_sort"] = -result["score"]
    result = (
        result.sort_values(by=["_tier", "_score_sort"], kind="mergesort")
        .drop(columns=["_tier", "_score_sort"])
        .reset_index(drop=True)
    )

    top_weights = format_top_weights(model.weights(), top_k=3)
    return result, top_weights
