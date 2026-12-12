"""Target-star-grouped stratified Train / Validation / Test splitting to prevent data leakage."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(slots=True)
class SplitDatasets:
    """Disjoint Train, Validation, and Test splits grouped by host star (kepid)."""

    train: list[Any]
    val: list[Any]
    test: list[Any]
    train_stars: set[int]
    val_stars: set[int]
    test_stars: set[int]

    def summary(self) -> dict[str, Any]:
        def _stats(items: list[Any], stars: set[int]) -> dict[str, Any]:
            pos = sum(1 for x in items if x.label == 1)
            neg = sum(1 for x in items if x.label == 0)
            return {
                "total_kois": len(items),
                "unique_stars": len(stars),
                "confirmed_pos": pos,
                "false_positive_neg": neg,
                "positive_rate": round(pos / len(items), 4) if items else 0.0,
            }

        return {
            "train": _stats(self.train, self.train_stars),
            "val": _stats(self.val, self.val_stars),
            "test": _stats(self.test, self.test_stars),
            "star_overlap_train_val": len(self.train_stars & self.val_stars),
            "star_overlap_train_test": len(self.train_stars & self.test_stars),
            "star_overlap_val_test": len(self.val_stars & self.test_stars),
        }


def stratified_group_split(
    records: Sequence[Any],
    *,
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> SplitDatasets:
    """Split KOI records strictly by host star (kepid), preserving class balance across splits.

    Multi-planet systems (multiple KOIs sharing a kepid) are always assigned to the same split
    so stellar noise characteristics and shared host parameters never leak across Train/Val/Test.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    star_groups: dict[int, list[Any]] = defaultdict(list)
    for rec in records:
        star_groups[int(rec.kepid)].append(rec)

    pos_stars: list[int] = []
    neg_stars: list[int] = []
    for kepid in sorted(star_groups.keys()):
        group = star_groups[kepid]
        has_pos = any(r.label == 1 for r in group)
        if has_pos:
            pos_stars.append(kepid)
        else:
            neg_stars.append(kepid)

    rng = random.Random(seed)
    rng.shuffle(pos_stars)
    rng.shuffle(neg_stars)

    def _partition(stars: list[int]) -> tuple[list[int], list[int], list[int]]:
        n = len(stars)
        if n < 3:
            return stars, [], []
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        if n_test + n_val >= n:
            n_test = max(1, n // 4)
            n_val = max(1, n // 5)
        n_train = n - n_val - n_test
        return (
            stars[:n_train],
            stars[n_train : n_train + n_val],
            stars[n_train + n_val :],
        )

    tr_p, va_p, te_p = _partition(pos_stars)
    tr_n, va_n, te_n = _partition(neg_stars)

    train_stars = set(tr_p + tr_n)
    val_stars = set(va_p + va_n)
    test_stars = set(te_p + te_n)

    assert not (train_stars & val_stars)
    assert not (train_stars & test_stars)
    assert not (val_stars & test_stars)

    train = [r for s in sorted(train_stars) for r in star_groups[s]]
    val = [r for s in sorted(val_stars) for r in star_groups[s]]
    test = [r for s in sorted(test_stars) for r in star_groups[s]]

    return SplitDatasets(
        train=train,
        val=val,
        test=test,
        train_stars=train_stars,
        val_stars=val_stars,
        test_stars=test_stars,
    )
