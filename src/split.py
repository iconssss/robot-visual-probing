"""Episode-level split helpers that prevent temporal frame leakage."""

from __future__ import annotations

import random
from collections.abc import Iterable


def split_episode_ids(episode_ids: Iterable[int], train_fraction: float, seed: int) -> tuple[set[int], set[int]]:
    """Make a deterministic disjoint episode split, never a frame split."""
    unique_ids = sorted(set(int(item) for item in episode_ids))
    if len(unique_ids) < 2:
        raise ValueError("At least two complete episodes are required for train/validation splitting.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1.")
    shuffled = unique_ids.copy()
    random.Random(seed).shuffle(shuffled)
    train_count = min(max(1, round(len(shuffled) * train_fraction)), len(shuffled) - 1)
    return set(shuffled[:train_count]), set(shuffled[train_count:])
