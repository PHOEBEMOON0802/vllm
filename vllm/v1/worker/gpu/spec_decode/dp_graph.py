# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Joint graph selection for data-parallel adaptive verification."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass
class VerificationPlan:
    graphs: NDArray[np.int64]
    num_reqs: int
    # Expected outputs indexed by draft budget, including one bonus per request.
    expected: np.ndarray
    draft_ms: float
    verify_ms: np.ndarray

    def choose(
        self,
        tokens: torch.Tensor,
        rank: int,
        reduce: Callable[[torch.Tensor], object],
    ) -> int:
        """Return a smaller shared graph only for a strict throughput gain."""
        low, high = int(tokens.min()), int(tokens.max())
        if low == high:
            return high

        # Match refill_draft_budget: each rank fills its graph up to its own
        # scheduled draft and logits limits, already applied to expected.
        k = np.clip(self.graphs - self.num_reqs, 0, self.expected.size - 1)
        rows: NDArray[np.float64] = np.zeros(
            (tokens.numel(), 3, self.graphs.size), dtype=np.float64
        )
        rows[rank, 0] = self.graphs
        rows[rank, 1] = np.where(self.graphs >= self.num_reqs, self.expected[k], 0)
        rows[rank, 2] = self.draft_ms + self.verify_ms[self.graphs]
        reduce(torch.from_numpy(rows))

        # Check the grid after the collective. Only the grid length was
        # agreed in the dispatch vote, so local bucket boundaries may differ.
        if (
            not np.all(rows[:, 0] == self.graphs)
            or not np.isfinite(rows).all()
            or np.any(rows[:, 2] <= 0)
        ):
            return high
        start = int(self.graphs.searchsorted(low))
        stop = int(self.graphs.searchsorted(high))
        if start == stop or stop == self.graphs.size:
            return high
        scores = rows[:, 1].sum(axis=0) / rows[:, 2].max(axis=0)
        scores[np.any(rows[:, 1] <= 0, axis=0)] = 0
        best = start + int(scores[start:stop].argmax())
        return int(self.graphs[best]) if scores[best] > scores[stop] else high
