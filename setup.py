"""Build cucollide with a prebuilt CUDA extension (``cucollide._C``).

Usage:
    pip install .                # build against the installed torch
    pip install -e .             # editable install (development)

Requirements at build time:
    - PyTorch with CUDA support already installed (we link against it)
    - CUDA toolkit (nvcc) matching the PyTorch CUDA version
    - ninja (faster builds; falls back to distutils if absent)

Set ``TORCH_CUDA_ARCH_LIST`` (e.g. "8.0;8.6;9.0+PTX") to control target
architectures; by default torch builds for the GPUs visible at build time.

If building the extension is not possible on the target machine, the package
also works without it: ``cucollide._ext`` falls back to JIT compilation on
first import (see cucollide/_ext/__init__.py).
"""

import os

from setuptools import setup

try:
    import torch  # noqa: F401
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "cucollide", "_ext", "sources")


def _sources():
    out = []
    for name in sorted(os.listdir(_SRC)):
        if name.endswith(".cpp") or name.endswith(".cu"):
            out.append(os.path.join("cucollide", "_ext", "sources", name))
    return out


ext_modules = []
cmdclass = {}
if _HAS_TORCH and (torch.cuda.is_available() or os.environ.get("FORCE_CUDA", "0") == "1"):
    ext_modules = [
        CUDAExtension(
            name="cucollide._C",
            sources=_sources(),
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--expt-relaxed-constexpr", "--use_fast_math"],
            },
        )
    ]
    cmdclass = {"build_ext": BuildExtension}
else:
    print(
        "WARNING: torch with CUDA not found at build time; installing without a "
        "prebuilt extension. cucollide will JIT-compile on first import instead. "
        "Set FORCE_CUDA=1 to force building (e.g. in a docker image without a GPU)."
    )

setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
