"""Skip the whole suite when no CUDA GPU is available (cucollide is GPU-only)."""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    collect_ignore_glob = ["*"]
    print("cucollide tests skipped: no CUDA device available")
