# CLAUDE.md — cucollide

Standalone open-source extraction of a BVH + IPC-barrier CUDA collision module
(from `../collision/collision/`, a GarmentFormer project). PyTorch CUDA
extension: LBVH broadphase + point-triangle / edge-edge penalty forces, tensor
in / tensor out.

## Read first
- **[HANDOFF.md](HANDOFF.md)** — full development handoff: current status,
  what's applied vs pending, next-step priorities. Start here.
- **[KNOWN_ISSUES.md](KNOWN_ISSUES.md)** — pre-release review output (55
  findings, 94/98 verified) with file:line + ready-to-apply fix recipes.

## Environment reality
This code was reviewed and hardened but **never compiled** in the authoring
environment (no `torch`/`nvcc`; only a bare RTX 5090). Before trusting any
change: build and run the tests on a real GPU.

```bash
pip install . --no-build-isolation      # needs torch(CUDA) + nvcc + ninja
python tests/test_corners.py            # regression safety net — keep it green
```

If the build fails, suspect the 4 CUDA files edited during hardening:
`_ext/sources/{cuda_common.cuh, broadphase.cu, dmin.cu, closest_point.cu}`.

## Working rules for this repo
- All changes live in `cucollide/`; the original `../collision/` is untouched
  reference.
- After editing a CUDA file: **rebuild + run `test_corners.py`** every time
  (the original author could not compile here, so tests are the only safety net).
- Adding a kernel: bind in `_ext/sources/binding.cpp` → export in
  `_ext/__init__.py` → re-export in `cucollide/__init__.py` → document in
  `docs/api.md` → add a case to `tests/test_corners.py`.
- Top pending priority: **default-stream / no-CUDAGuard** (KNOWN_ISSUES C2) —
  until fixed the library is only safe on cuda:0 / default stream.

## Facts (verified, don't re-litigate)
float32-only (`Scalar` in `cuda_common.cuh`); F ≥ 2 faces required; CCW winding
only matters for `query_signed_distance`; penalty forces (no CCD); Karras LBVH
topology and all PT/EE distance gradients are verified correct.
