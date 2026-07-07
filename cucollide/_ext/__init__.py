"""CUDA extension loader for cucollide.

Resolution order:

1. **Prebuilt binary** ``cucollide._C`` — produced by ``pip install .`` via
   ``setup.py`` (torch ``CUDAExtension``). Fast import, no compiler needed at
   runtime.
2. **JIT fallback** — if no prebuilt binary is found (e.g. the repo was
   copied/vendored into another project without installation), the sources are
   compiled on first import with ``torch.utils.cpp_extension.load``. Requires
   ``nvcc`` (matching the PyTorch CUDA version) and ``ninja``. The build is
   cached at ``$TORCH_EXTENSIONS_DIR`` (default ``~/.cache/torch_extensions``),
   so only the first import pays the compile cost (typically 1-3 minutes).

Set ``CUCOLLIDE_FORCE_JIT=1`` to skip the prebuilt binary and always JIT.
"""

import os

__all__ = [
    "BVH",
    "compute_ipc_force",
    "compute_ipc_ee_force",
    "compute_ipc_pt_force_self",
    "compute_ipc_ee_force_self",
    "compute_pt_dmin",
    "compute_ee_dmin",
    "compute_pt_dmin_face_side",
    "compute_pt_dmin_self",
    "compute_ee_dmin_self",
    "compute_pt_signed_distance",
]

_ext = None

if os.environ.get("CUCOLLIDE_FORCE_JIT", "0") != "1":
    try:
        from cucollide import _C as _ext  # prebuilt via setup.py
    except ImportError:
        _ext = None

if _ext is None:
    from torch.utils.cpp_extension import load as _load

    _HERE = os.path.dirname(os.path.abspath(__file__))
    _SRC = os.path.join(_HERE, "sources")

    def _list_sources():
        src = []
        for name in sorted(os.listdir(_SRC)):
            if name.endswith(".cpp") or name.endswith(".cu"):
                src.append(os.path.join(_SRC, name))
        return src

    _ext = _load(
        name="cucollide_jit",
        sources=_list_sources(),
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "--use_fast_math"],
        extra_cflags=["-O3"],
        verbose=os.environ.get("CUCOLLIDE_VERBOSE_BUILD", "0") == "1",
    )


BVH = _ext.BVH
compute_ipc_force = _ext.compute_ipc_force
compute_ipc_ee_force = _ext.compute_ipc_ee_force
compute_ipc_pt_force_self = _ext.compute_ipc_pt_force_self
compute_ipc_ee_force_self = _ext.compute_ipc_ee_force_self
compute_pt_dmin = _ext.compute_pt_dmin
compute_ee_dmin = _ext.compute_ee_dmin
compute_pt_dmin_face_side = _ext.compute_pt_dmin_face_side
compute_pt_dmin_self = _ext.compute_pt_dmin_self
compute_ee_dmin_self = _ext.compute_ee_dmin_self
compute_pt_signed_distance = _ext.compute_pt_signed_distance
