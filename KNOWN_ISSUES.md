# Known issues & hardening roadmap

This file is the output of a deep pre-open-source review of the CUDA collision
code (LBVH build, broadphase, IPC force/distance math, dmin/closest-point,
pybind bindings, Python layer). Six independent reviewers produced 55 findings;
an adversarial verification pass confirmed 94 of 98 votes. Findings are grouped
by severity below.

**Status legend**

- ✅ **Applied** — fixed in this repository (see the cited file).
- ⏳ **Pending** — not yet applied; a ready-to-use recipe is given.

> ⚠️ The applied fixes were **not compiled** in the authoring environment (no
> `nvcc`/`torch` available). Build once (`pip install . --no-build-isolation`)
> and run `python tests/test_corners.py` before relying on them.

The single most impactful pending item is **default-stream / no-CUDAGuard**
(C2): until it is fixed, the library is only safe on `cuda:0` under the default
stream. The most dangerous *silent* correctness items are the **near-parallel
edge** (C4) and **degenerate-triangle** (M3) NaN/spurious-force paths.

---

## Critical

### C1 — CUDA errors aborted the host process ✅ Applied
`_ext/sources/cuda_common.cuh`

`CUDA_CHECK` / `CHECK_KERNEL_ERROR` called `std::abort()` on any CUDA error, so
an out-of-memory `cudaMalloc` (e.g. `BVH(max_primitives=10**9)`) or an async
kernel fault killed the user's whole interpreter — training job, notebook,
inference server — with no catchable exception. **Fix applied:** both macros now
`throw std::runtime_error(...)`, which pybind11 translates to a Python
`RuntimeError`.

### C2 — All kernels run on the legacy default stream; no CUDAGuard ⏳ Pending
`bvh.cu`, `broadphase.cu`, `ipc_force.cu`, `dmin.cu`, `closest_point.cu` (every `<<<>>>` launch, both cub calls, all `cudaMemcpy`)

Nothing calls `at::cuda::getCurrentCUDAStream()` or sets `c10::cuda::CUDAGuard`.
Two failure modes for a public extension:

1. **Non-default stream** — under `with torch.cuda.stream(s):`, CUDA graphs, or
   `torch.compile(mode="reduce-overhead")`, the input tensors are still being
   produced on stream `s` while these kernels launch on the legacy stream (which
   does **not** implicitly sync with PyTorch's `cudaStreamNonBlocking` streams)
   → race → wrong results or crashes.
2. **Multi-GPU** — `MeshCollider(device="cuda:1")` allocates buffers on device 1,
   but launches happen on the caller's *current* device (usually 0) →
   `cudaErrorIllegalAddress`.

**Recipe** (mechanical, ~1 day; apply at the top of every C++ entry point):

```cpp
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
// ...
const c10::cuda::CUDAGuard guard(first_tensor.device());
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
my_kernel<<<grid, block, 0, stream>>>(...);
// cub: pass the stream as the trailing argument
cub::DeviceRadixSort::SortPairs(..., num, 0, sizeof(uint32_t)*8, stream);
cub::DeviceReduce::Reduce(..., stream);
// host reads: cudaMemcpyAsync(..., stream); then stream-sync, not device-sync
```

Also record the BVH's device at build time and
`TORCH_CHECK(query.device() == bvh_device, ...)` in each query.

### C3 — Signed pair counter can wrap past `INT_MAX` → out-of-bounds writes ✅ Applied
`_ext/sources/broadphase.cu` (both traversal kernels + host count checks)

`out_count` is a signed `int`; every leaf hit does `atomicAdd(out_count, 1)`
even past `max_pairs`. With a mis-scaled `d_hat` (wrong units) that overlaps
everything, the counter can exceed 2.15e9, wrap negative, and a negative `slot`
passed the `slot < max_pairs` test → negative-offset device writes corrupting
neighboring tensors. **Fix applied:** the write guard is now
`slot >= 0 && slot < max_pairs`, and the host check is
`host_count >= 0 && host_count <= max_pairs` with a units hint in the message.

### C4 — Near-parallel edge pairs return `d²=0` → inf/NaN or huge wrong forces ⏳ Pending
`_ext/sources/distance.cuh:106` (guard) vs `:399-400` (classifier)

`edge_edge_distance_type` flags "parallel" only when
`|u×v|² < 1e-20·max(1, a·c)`, but `line_line_distance_sq` returns `0.0` whenever
`|u×v|² < 1e-16` (absolute). In the window `[1e-20·max(1,ac), 1e-16)` the pair
is classified `EA_EB`, distance is reported as 0, the barrier fires at maximum
strength for edges at *any* true separation, and the gradient's unguarded
`1/n2` (≈2.6e38–1e40) overflows float32 → `inf`/`NaN` scattered into the force.
Reproduced: 5 mm edges at 1e-5 rad, separated by 1e-4 m.

**Recipe:** make the two thresholds consistent — in `line_line_distance_sq`
(and the `1/n2` in `line_line_distance_gradient`) test
`n2 < PARALLEL_THRESHOLD * max(1, (p1-p0).sqNorm() * (p3-p2).sqNorm())` and, when
parallel, route to `edge_edge_parallel_distance_type` / the point-line distance
instead of returning 0. Never return 0 from `line_line` for parallel input.

---

## Major

### M1 — No index-bounds validation on faces / edges / pairs ✅ Applied (Python layer) / ⏳ Pending (raw kernels)
`collider.py`, `self_collision.py`, `bvh.py` (applied); `binding.cpp`, `ipc_force.cu`, `dmin.cu` (pending)

Out-of-range indices (1-based OBJ indices, `-1` quad-triangulation padding, a
mismatched vertex buffer) dereference out-of-bounds device memory → illegal
access (poisons the CUDA context) or silent garbage forces. **Fix applied:**
`MeshCollider`, `SelfCollision`, `BVH.build`, and `compute_force` /
`query_dmin` now range-check faces/edges against the vertex count and raise
`ValueError`. **Still pending:** the raw `cucollide._ext.*` kernels that accept
a user-built `pairs` tensor (documented as "caller builds pairs") remain
unchecked — add a host `TORCH_CHECK(pairs.max() < size)` or an in-kernel
`if (idx < 0 || idx >= n) return;` guard, ideally behind a `validate=True` kwarg.

### M2 — `num_faces == 1` (and never-built BVH) silently returns zero pairs ⏳ Pending
`_ext/sources/broadphase.cu:148` (`"punt for now"`)

A single-triangle ground/test collider, or a `query` before `build()`, returns
an empty pair list with no error — cloth falls straight through. The high-level
classes guard with `≥ 2 faces`, but the raw `BVH` API does not.
**Recipe:** `TORCH_CHECK(num_faces > 0, "BVH.build() must run before query")`,
and either handle `num_faces == 1` with a direct single-AABB test or
`TORCH_CHECK`-fail on it.

### M3 — Degenerate / sliver triangles reach `P_T`: `d²=0` + divide-by-zero NaN gradient ⏳ Pending
`_ext/sources/distance.cuh:92` (distance) and `:177` (`1/n2` gradient)

`point_plane_distance_sq` returns 0 for `n2 < 1e-16`, and
`point_plane_distance_gradient` divides by `n2` unguarded. A degenerate face
(`t0==t1==t2`, or a repeated index `[a,a,b]`, or a sliver with `n2≈2.5e-17`)
classified `P_T` yields a spurious maximal barrier and an `inf`/`NaN` gradient.
**Recipe:** detect `n2 < tol` in `point_triangle_distance_type` and fall back to
the best point-segment distance over the three edges (never `P_T`); guard the
`1/n2` with the same epsilon; and reject degenerate faces at the Python API.

### M4 — Zero-length edge underestimates `d²` (phantom contacts) ⏳ Pending
`_ext/sources/distance.cuh:395`

When `a==0` (or `c==0`), `edge_edge_distance_type` returns `EA0_EB` /
`EA_EB0`, which measures distance to the **infinite line**, not the clamped
segment. 36% of random configs underestimate the true distance → phantom
contacts with a wrong force direction. **Recipe:** for `a==0`, classify by the
projection `t=(ea0-eb0)·v/c` and return `EA0_EB0` / `EA0_EB1` / `EA0_EB`
accordingly (mirror for `c==0`); replace the exact `==0.0` compares with a small
relative epsilon.

### M5 — `cuda_sim::BVH` rule-of-three violation + `init()` leak on re-init ⏳ Pending
`_ext/sources/bvh.cuh:15`, `bvh.cu:238`

`BVH` owns 10 raw device pointers freed in `~BVH` but declares no deleted
copy/move → any accidental copy double-frees. `BVH::init()` re-`cudaMalloc`s
without freeing, so calling it twice (a natural "resize") leaks all buffers.
**Recipe:** add `BVH(const BVH&) = delete; BVH& operator=(const BVH&) = delete;`
and factor the destructor's frees into a `release()` called at the top of
`init()`.

### M6 — Signed distance uses the winning face's *plane*, not the closest feature ⏳ Pending
`_ext/sources/closest_point.cu:121`

Pass 1 picks the closest face by exact PT distance (incl. vertex/edge features),
but pass 2 reports `dot(p-a, n̂)` to that face's plane. Near convex edges/vertices
this under- or mis-directs the recovery push (verified 0.71× on a right-angle
ridge), so `project_out_of_collider` can nudge cloth the wrong way every frame.
Also fully winding-dependent (see M7). **Recipe:** carry the closest-feature
`dtype` through the packed word (3 bits fit beside `face_id`), recompute the
closest point `q` in pass 2, and use `(p−q)/|p−q|` with a sign from an
angle-weighted pseudonormal.

### M7 — Winding assumption undocumented/unenforced; flipped faces push cloth *inward* ⏳ Pending (docs added)
`_ext/sources/closest_point.cu:114`, `make_collider_from_obj` (`process=False`)

`query_signed_distance` assumes globally consistent CCW-outward winding; one
flipped face makes an outside vertex read `sd < 0` and get pushed *into* the
collider. `make_collider_from_obj` loads with `process=False`, guaranteeing
nothing. **Partly addressed:** the requirement is now documented in
[docs/mesh_format.md](docs/mesh_format.md) and [docs/api.md](docs/api.md).
**Pending:** a construction-time winding check, or `mesh.fix_normals()` /
`is_winding_consistent` warning in the OBJ loader.

### M8 — `dmin.cu` / `closest_point.cu` entries skip contiguity / shape / device checks ⏳ Pending
`_ext/sources/dmin.cu:212,249,288,324,357`, `closest_point.cu:141`

Unlike `ipc_force.cu`/`broadphase.cu`, these check only `is_cuda` + dtype. A
strided/transposed (non-contiguous) view → silently wrong distances with no
error; a mis-shaped `pairs` → OOB. These kernels are exported raw at package
top level. **Recipe:** copy the `ipc_force.cu` validation block (contiguity,
`[N,3]`/`[E,2]`/`pairs [M,2]` shapes, same-device) into all six entries.

### M9 — Packaging: JIT-at-import, stale extension name, CPU-import fails ✅ Partially applied / ⏳ Pending
`cucollide/_ext/__init__.py`, `setup.py`, `pyproject.toml`

The original imported at package load, JIT-compiled `verbose=True`, and named
the extension `garmentformer_collision_ext` (cache/module collision risk).
**Applied in this repo:** a prebuilt `CUDAExtension('cucollide._C')` via
`setup.py`, with a **JIT fallback** renamed `cucollide_jit` (quiet unless
`CUCOLLIDE_VERBOSE_BUILD=1`); see [cucollide/_ext/__init__.py](cucollide/_ext/__init__.py).
**Pending for a full release:** publish a torch×CUDA wheel matrix
(`TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX"`), embed `__version__` in
the JIT name so caches never collide across releases, and make a CPU-only
`import cucollide` degrade gracefully (defer the extension load to first use).

### M10 — `compute_force` has no `max_pairs` escape hatch ⏳ Pending
`collider.py:163`

`MeshCollider.compute_force` calls the broadphase with the default
`max(1024, 64·N)` cap and exposes no override; a dense-contact frame overflows
and raises with no recourse from the public API. **Recipe:** catch the overflow
in the `BVH.query_*` wrappers and retry at the reported count (or double until it
fits), and/or plumb a `max_pairs` kwarg through `MeshCollider`.

### M11 — `compute_ogc_bound` silently voids its non-penetration guarantee ⏳ Pending
`ogc.py:126`

The advertised inductive guarantee needs all three distance terms, but
`dmin_eg` / `dmin_t` are optional and, when `None`, are replaced by the sentinel
`r_search` (no constraint) — so the natural PT-only call permits EE / sharp-face
tunneling inside the "guaranteed" step, silently. `r_search` also doubles as
both the search radius and the missing-term sentinel. **Recipe:** require the
guarantee-relevant terms (or an explicit `allow_missing_terms=True`) and pass
the sentinel as its own parameter.

---

## Minor / info (documented, mostly not applied)

| # | Location | Issue | Suggested fix |
|---|---|---|---|
| N1 | `broadphase.cu:59` | Traversal stack fixed at 64 with **silent** subtree drop on overflow; `max_stack_size` is computed but never checked. Proven ≤ 62 for < 2³¹ prims today, so currently unreachable — but only 2 slots of headroom. | `TORCH_CHECK(bvh.getMaxStackSize()+1 <= 64)` in each query (free, exact). |
| N2 | `bvh.cu:200` | `k_MergeUp` reads the sibling AABB after only a relaxed `atomicMax` — formally racy under the CUDA memory model (works in practice). | Add `__threadfence();` before the sibling read, or use `cuda::atomic_ref` acq/rel. |
| N3 | `broadphase.cu:41 vs 104` | Inconsistent NaN semantics: the PT kernel drops a NaN query (0 pairs); the EE kernel fans a NaN edge out to **every** leaf. | Use the same inclusive form in both; optional `torch.isfinite` debug check in the wrappers. |
| N4 | `bvh.cu:109,136` | Absolute epsilons (1e-4 AABB margin, 1e-6 extent floor) are scale-dependent → sub-mm scenes degrade toward all-pairs; km scenes lose the margin. | Make the margin relative to scene extent, or expose it as a `build()` arg. |
| N5 | `_ext/__init__.py` build flags | `--use_fast_math` applied globally, incl. the barrier `logf` near its pole and near-degenerate sign tests. | Drop by default; gate behind an env var, or restrict to the broadphase TU. |
| N6 | `distance.cuh:417` | Dead re-check of `parallel_tolerance` inside the `else` branch (0 hits over 100k+ configs). | Delete, or repurpose with a larger tolerance to route near-parallel interior cases to point-line (helps C4). |
| N7 | `cuda_common.cuh:10` | float32-only: at `d_hat≈5e-4`, contact-gap relative error is ~1.5e-4 at |x|≈1, ~5% at |x|≈256. | Document a supported coordinate range (`|x| ≲ 100·d_hat/eps32`); recommend re-centering near origin; optional float64 build. |
| N8 | `closest_point.cu:69`, `dmin.cu` | NaN distance became a 0 winner via `fmaxf(NaN,0)`. | ✅ **Applied** — `if (!((float)d2 >= 0.0f)) return;` guards added in all 6 kernels. |
| N9 | `collider.py:100` | `set_pose(transform)` / `translate` are absolute **from the rest pose**, not cumulative; `set_pose(verts=...)` is discarded by a later `transform`. | ✅ Documented in [docs/api.md](docs/api.md#pose); consider `update_rest(verts=...)`. |
| N10 | `collider.py:160` | `compute_force` silently H2D-copies / downcasts `garment_pos` every call; returns on the collider's device. | Warn once on implicit copy, or raise on device mismatch. |
| N11 | `bvh.py:68` | The BVH carries no primitive-kind tag: an edge query on a face BVH returns face ids as "edge ids" (silently wrong physics). | Tag the build kind; raise on mismatched query. High-level classes are unaffected. |
| N12 | `bvh.cu:300` | `cub` return codes ignored. | Wrap in `CUDA_CHECK` (now that it throws). |
| N13 | `binding.cpp:162` | No thread-safety story; a shared `BVH` is safe only by GIL accident. | Document "one BVH per thread"; add a mutex if the GIL is ever released. |

---

## Verified sound (no change needed)

These were investigated and cleared — recorded so they are not re-litigated:

- **Karras LBVH topology** — `determineRange`/`findSplit`/`k_BuildBVHInternal`
  match a brute-force reference on random, all-duplicate, few-distinct, and
  adversarial-comb Morton inputs; the `mergeIdx` (code<<32 | index) tie-break
  makes even all-equal codes build a valid tree.
- **IPC gradients** — all four `d²` gradients + the full PT (7) and EE (9)
  classifier/assembly pipelines + the barrier derivative match central finite
  differences to ~5e-10, and 100k brute-force distance cross-checks to ~5e-11
  (confirms every kernel slot mapping).
- **`atomicMinFloat`** — the CAS idiom is livelock-free and correct (compares in
  float space); only its comment is misleading.
- **uint64 `(d²<<32 | face_id)` packing** — order-correct; the `0xFFFF…`
  sentinel matches `torch::full(-1, int64)` and is unreachable by real packs.
- **`SelfCollision` `a<b` EE dedup** — provably sound against the leaf-side-only
  AABB inflation; only zero-force boundary pairs can differ.
- **dmin `min(dist, r_init)` clamp** — consistent with the only consumer
  (`ogc.py`, purely min-based); re-document as a clamp, not a distinguishable
  sentinel.
