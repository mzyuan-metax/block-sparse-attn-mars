"""pytest configuration for the block-sparse-attn-mars functional test suite.

Environment contract (documented in mars/tests/README.md):
- HPCC_PATH must be exported *before* torch is imported (the torch hpcc
  integration keys off it: ``torch._utils_internal.USE_HPCC``). ``run_all.sh``
  exports it automatically; when running pytest by hand, source ``env.sh``
  first.
- A Mars GPU must be visible (CUDA_VISIBLE_DEVICES). The suite is
  GPU-only; collection skips cleanly when no GPU is present so that the
  repo stays importable on CPU-only machines.
"""

import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent          # <repo>/mars/tests
REPO_ROOT = HERE.parents[1]                     # <repo>  (mars/tests -> mars -> repo)

# Sanity check on the relative-path derivation (runner reproducibility gate):
# the repo root must contain the package and the build script.
if not (REPO_ROOT / "block_sparse_attn").is_dir() or not (REPO_ROOT / "setup.py").is_file():
    raise RuntimeError(
        f"mars/tests path derivation failed: {REPO_ROOT} does not look like the "
        "repo root (expected block_sparse_attn/ and setup.py there). "
        "Do not 'fix' this by adding another parent level without checking the layout."
    )

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if not os.environ.get("HPCC_PATH"):
    raise RuntimeError(
        "HPCC_PATH is not set. Export it before importing torch "
        "(run_all.sh does this automatically; for manual runs: source mars/tests/env.sh)."
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: test requires a Mars GPU")


@pytest.fixture(scope="session", autouse=True)
def _require_gpu():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA/HPCC device visible (set CUDA_VISIBLE_DEVICES)", allow_module_level=False)
    yield
