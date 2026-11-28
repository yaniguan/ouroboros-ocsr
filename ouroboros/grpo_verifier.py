"""Collision-free ``ouroboros.grpo_verifier`` alias for ``lab.grpo_verifier``.

``YLM/scripts/profile_gpu.py`` prepends the ``YLM`` repo root to ``sys.path``, which also
contains a top-level ``lab/`` package. Re-exporting the verifier and ``make_profile_workload``
under ``ouroboros.grpo_verifier`` keeps ``--workload ouroboros.grpo_verifier:make_profile_workload``
working alongside ``lab.grpo_verifier:make_profile_workload`` regardless of ``sys.path`` order.
"""

from __future__ import annotations

from lab.grpo_verifier import (
    OCSRVerifier,
    benchmark_batch_sizes,
    main,
    make_profile_workload,
    make_verifier,
    nvtx_range,
)

__all__ = [
    "OCSRVerifier",
    "benchmark_batch_sizes",
    "main",
    "make_profile_workload",
    "make_verifier",
    "nvtx_range",
]

if __name__ == "__main__":
    raise SystemExit(main())
