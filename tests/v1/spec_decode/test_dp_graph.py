# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise DP verification graph selection on real CPU process groups."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
import torch.distributed as dist

from vllm.v1.worker.gpu.spec_decode.dp_graph import VerificationPlan


def _choose(plans: list[VerificationPlan], *tokens: int) -> list[int]:
    def run(rank: int) -> int:
        store = dist.FileStore(str(Path(tmp) / "store"), len(plans))
        group = dist.ProcessGroupGloo(store, rank, len(plans), timedelta(seconds=10))

        def reduce(rows: torch.Tensor) -> None:
            group.allreduce([rows]).wait()

        return plans[rank].choose(torch.tensor(tokens, device="cpu"), rank, reduce)

    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=len(plans)) as pool,
    ):
        return list(pool.map(run, range(len(plans))))


def _plan(n, expected, costs, graphs=(2, 4, 6)):
    grid = np.array(graphs, dtype=np.int64)
    verify = np.zeros(7)
    verify[grid] = costs
    return VerificationPlan(grid, n, np.array(expected), 0.5, verify)


def test_joint_graph_accounts_for_refill_and_slowest_rank():
    # At graph sizes 2, 4, 6 the aggregate outputs are 4, 5.5, 6.5.
    # The critical path takes 2, 2.5, 3.25 ms, respectively.
    small = _plan(1, [1, 2], [1.5, 2, 2.75])
    large = _plan(2, [2, 2.8, 3.5, 4.1, 4.5], [1.5, 1.8, 2.5])
    assert _choose([small, large], 2, 6) == [4, 4]


def test_graph_cannot_drop_mandatory_tokens():
    small = _plan(1, [1, 2], [0.1, 3, 5])
    large = _plan(5, [5, 6], [0.1, 3, 5])
    assert _choose([small, large], 2, 6) == [6, 6]


@pytest.mark.parametrize(
    "peer",
    [
        _plan(2, [2, 2, 2, 2], [2, 2, 2]),
        _plan(2, [2, 2, 2, 2], [1, 2, np.nan]),
        _plan(2, [2, 2, 2, 2], [1, 2, 3], graphs=(2, 5, 6)),
    ],
    ids=["tie", "invalid-cost", "grid-mismatch"],
)
def test_fallback_keeps_original_unpadded_count(peer):
    local = _plan(1, [1, 2], [2, 2, 2])
    assert _choose([local, peer], 2, 5) == [5, 5]
