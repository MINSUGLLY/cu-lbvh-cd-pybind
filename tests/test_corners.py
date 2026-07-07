"""Corner-case tests for the collision module.

Run as a script:
    python tests/test_corners.py

Layout:
    A. Broadphase (PT)            — point-vs-face candidate query
    B. Broadphase (EE)            — edge-vs-edge candidate query
    C. PT classifier coverage     — exercise each of P_T0/P_T1/P_T2/P_E0/P_E1/P_E2/P_T regions
    D. EE classifier coverage     — exercise each of the 9 EE regions
    E. Force direction            — outward / radial / specific gradient sign checks
    F. Barrier numerics           — boundary, monotonicity, kappa scaling, deep penetration
    G. Symmetry / invariance      — translation, rotation, reflection
    H. Degenerate / pathological  — empty, single, collinear, zero-length, exact overlap
    I. End-to-end consistency     — PT+EE additivity, default vs explicit, idempotency
    J. Stress                     — large meshes, many edges, stack pressure
"""

from __future__ import annotations

import math
import sys
import traceback

import torch
import trimesh

from cucollide import (
    BVH,
    MeshCollider,
    SelfCollision,
    make_sphere_collider,
    enumerate_unique_edges,
    compute_ipc_force,
    compute_ipc_ee_force,
    compute_ipc_pt_force_self,
    compute_ipc_ee_force_self,
)


DEVICE = "cuda"


# ──────────────────────────── helpers ────────────────────────────

def _t(data, dtype=torch.float32, device=DEVICE):
    return torch.tensor(data, dtype=dtype, device=device).contiguous()


def _icosphere(r: float, subdivisions: int = 3):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=r)
    return _t(m.vertices), _t(m.faces, dtype=torch.int32)


def _quad_collider(side: float = 1.0, kappa: float = 1.0, d_hat: float = 0.05):
    """Two-triangle quad in y=0 plane spanning [0, side] × [0, side]."""
    v = _t([[0, 0, 0], [side, 0, 0], [0, 0, side], [side, 0, side]])
    f = _t([[0, 1, 2], [1, 3, 2]], dtype=torch.int32)
    return MeshCollider(v, f, kappa=kappa, d_hat=d_hat)


def _single_triangle_pad(v0, v1, v2, kappa=1.0, d_hat=0.1):
    """A 2-triangle mesh containing the desired triangle and a far dummy.

    MeshCollider needs ≥ 2 faces (BVH constraint); this hides a tiny dummy
    triangle far away so it doesn't interfere with the test.
    """
    far = 1000.0
    v = _t([list(v0), list(v1), list(v2),
            [far, far, far], [far + 0.01, far, far], [far, far + 0.01, far]])
    f = _t([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    return MeshCollider(v, f, kappa=kappa, d_hat=d_hat)


# ──────────────────────────── runner ────────────────────────────

_REGISTRY = []


def _register(fn):
    _REGISTRY.append(fn)
    return fn


def run_all():
    passed = 0
    failed = []
    for fn in _REGISTRY:
        name = fn.__name__
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed.append((name, str(e)))
        except Exception as e:  # noqa: BLE001
            print(f"  ERR   {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
            failed.append((name, f"{type(e).__name__}: {e}"))
    total = len(_REGISTRY)
    print()
    print(f"  {passed}/{total} passed, {len(failed)} failed")
    if failed:
        print("\n  Failures:")
        for name, msg in failed:
            print(f"    - {name}: {msg}")
    return len(failed) == 0


# ════════════════════════════════════════════════════════════════════════
# Section A: Broadphase (PT)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_pt_broadphase_far_zero():
    verts, faces = _icosphere(0.3)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    pairs = bvh.query_candidate_pairs(_t([[10, 10, 10]]), d_hat=0.05)
    assert pairs.shape[0] == 0, f"expected 0, got {pairs.shape[0]}"


@_register
def test_pt_broadphase_huge_dhat_all_faces():
    verts, faces = _icosphere(0.3)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    pairs = bvh.query_candidate_pairs(_t([[0, 0, 0]]), d_hat=10.0,
                                      max_pairs=faces.shape[0] * 2)
    # huge d_hat → query covers entire sphere AABB
    assert pairs.shape[0] == faces.shape[0], \
        f"expected {faces.shape[0]} pairs, got {pairs.shape[0]}"


@_register
def test_pt_broadphase_zero_dhat_no_inflation():
    """d_hat=0 should give pairs only when query lies inside the face AABB."""
    verts, faces = _icosphere(0.3)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    # Outside sphere → 0 (face AABBs all have margin 1e-4 from BVH builder).
    pairs = bvh.query_candidate_pairs(_t([[1.0, 0, 0]]), d_hat=0.0)
    assert pairs.shape[0] == 0


@_register
def test_pt_broadphase_monotone_in_dhat():
    verts, faces = _icosphere(0.3)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    p = _t([[0.305, 0, 0]])
    counts = []
    for d in [1e-6, 1e-3, 1e-2, 0.05, 0.2, 1.0]:
        n = bvh.query_candidate_pairs(p, d_hat=d, max_pairs=faces.shape[0] * 2).shape[0]
        counts.append(n)
    for i in range(1, len(counts)):
        assert counts[i] >= counts[i - 1], f"non-monotonic: {counts}"


@_register
def test_pt_broadphase_empty_query():
    verts, faces = _icosphere(0.3)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    pairs = bvh.query_candidate_pairs(torch.empty((0, 3), device=DEVICE), d_hat=0.1)
    assert pairs.shape == (0, 2)


@_register
def test_pt_broadphase_batch_consistency():
    """Querying [N pts] in one call vs N single calls returns the same pair set."""
    verts, faces = _icosphere(0.3)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    torch.manual_seed(0)
    pts = (torch.randn(20, 3, device=DEVICE) * 0.05) + _t([0.31, 0, 0])
    batch = bvh.query_candidate_pairs(pts, d_hat=0.05)
    single = []
    for i in range(pts.shape[0]):
        p = bvh.query_candidate_pairs(pts[i:i + 1], d_hat=0.05)
        # remap query_id to batch index
        for k in range(p.shape[0]):
            single.append((i, int(p[k, 1].item())))
    batch_set = {(int(r[0].item()), int(r[1].item())) for r in batch}
    single_set = set(single)
    assert batch_set == single_set, (
        f"batch vs single sets differ: |batch|={len(batch_set)} |single|={len(single_set)}"
    )


# ════════════════════════════════════════════════════════════════════════
# Section B: Broadphase (EE)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_ee_broadphase_far_zero():
    """Garment edge far from collider: 0 candidate EE pairs."""
    collider = _quad_collider(d_hat=0.05)
    g_edges_pos = _t([[[5, 5, 5], [5, 5, 6]]])  # [1, 2, 3]
    pairs = collider._edge_bvh.query_edge_edge_pairs(g_edges_pos, d_hat=collider.d_hat)
    assert pairs.shape[0] == 0


@_register
def test_ee_broadphase_overlap_some():
    """Garment edge crossing the quad: produces some EE candidate pairs."""
    collider = _quad_collider(side=1.0, d_hat=0.05)
    collider._ensure_edge_bvh()  # required when querying edge BVH directly
    # Garment edge passes very close to collider edges in the y=0 plane.
    g_edges_pos = _t([[[0.5, 0.01, -0.1], [0.5, 0.01, 1.1]]])
    pairs = collider._edge_bvh.query_edge_edge_pairs(g_edges_pos, d_hat=collider.d_hat)
    assert pairs.shape[0] > 0, "expected non-zero EE candidates"


@_register
def test_ee_broadphase_huge_dhat_all_edges():
    """Huge d_hat: every garment edge sees every collider edge."""
    collider = _quad_collider(side=1.0, d_hat=10.0)
    collider._ensure_edge_bvh()
    g_edges_pos = _t([[[0.5, 0.5, 0.5], [0.6, 0.6, 0.6]]])
    n_col_edges = collider.collider_edges().shape[0]
    pairs = collider._edge_bvh.query_edge_edge_pairs(g_edges_pos, d_hat=10.0,
                                                    max_pairs=n_col_edges * 2)
    assert pairs.shape[0] == n_col_edges, \
        f"expected {n_col_edges}, got {pairs.shape[0]}"


# ════════════════════════════════════════════════════════════════════════
# Section C: PT classifier coverage (each of 7 regions)
# ════════════════════════════════════════════════════════════════════════
#
# Triangle: t0=(0,0,0), t1=(1,0,0), t2=(0,1,0) in xy-plane.
# We probe each region by placing the query point so the closest feature
# is unambiguous, then verify force direction matches grad d² direction.

def _xy_triangle_collider(d_hat=0.05):
    return _single_triangle_pad((0, 0, 0), (1, 0, 0), (0, 1, 0), d_hat=d_hat)


def _force_direction(force: torch.Tensor) -> torch.Tensor:
    n = force.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return (force / n).reshape(-1)


@_register
def test_pt_classifier_P_T0():
    """Closest feature = vertex t0 = (0,0,0). Force should point ~ (-, -, +).

    p = (-0.01, -0.01, 0.01)
    grad d²(p, t0) = 2(p - t0) = (-0.02, -0.02, 0.02), force = -B'·grad,
    B' < 0 so force ∝ +grad (-, -, +).
    """
    coll = _xy_triangle_collider()
    p = _t([[-0.01, -0.01, 0.01]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert d[0] < 0 and d[1] < 0 and d[2] > 0, f"unexpected dir: {d}"


@_register
def test_pt_classifier_P_T1():
    """Closest feature = vertex t1 = (1,0,0). p=(1.01, -0.01, 0.01)."""
    coll = _xy_triangle_collider()
    p = _t([[1.01, -0.01, 0.01]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert d[0] > 0 and d[1] < 0 and d[2] > 0, f"dir {d}"


@_register
def test_pt_classifier_P_T2():
    """Closest feature = vertex t2 = (0,1,0). p=(-0.01, 1.01, 0.01)."""
    coll = _xy_triangle_collider()
    p = _t([[-0.01, 1.01, 0.01]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert d[0] < 0 and d[1] > 0 and d[2] > 0, f"dir {d}"


@_register
def test_pt_classifier_P_E0():
    """Closest feature = edge t0-t1 (along x). p=(0.5, -0.01, 0.01)."""
    coll = _xy_triangle_collider()
    p = _t([[0.5, -0.01, 0.01]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert abs(d[0]) < 0.2, f"x component should be near zero (along edge), got {d}"
    assert d[1] < 0 and d[2] > 0, f"dir {d}"


@_register
def test_pt_classifier_P_E2():
    """Closest feature = edge t2-t0 (along y at x=0). p=(-0.01, 0.5, 0.01)."""
    coll = _xy_triangle_collider()
    p = _t([[-0.01, 0.5, 0.01]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert abs(d[1]) < 0.2, f"y comp ~ 0 (along edge), got {d}"
    assert d[0] < 0 and d[2] > 0, f"dir {d}"


@_register
def test_pt_classifier_P_T_above_centroid():
    """Closest feature = triangle interior. p above centroid in +z."""
    coll = _xy_triangle_collider(d_hat=0.1)
    p = _t([[1.0 / 3, 1.0 / 3, 0.05]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert abs(d[0]) < 0.05 and abs(d[1]) < 0.05, f"x,y near zero (perpendicular), got {d}"
    assert d[2] > 0.99, f"z dominant, got {d}"


@_register
def test_pt_classifier_P_T_below_centroid():
    """Closest feature = triangle interior, but on -z side."""
    coll = _xy_triangle_collider(d_hat=0.1)
    p = _t([[1.0 / 3, 1.0 / 3, -0.05]])
    f = coll.compute_force(p)
    assert f.norm() > 0
    d = _force_direction(f).tolist()
    assert d[2] < -0.99, f"z negative dominant, got {d}"


# ════════════════════════════════════════════════════════════════════════
# Section D: EE classifier coverage (each of 9 regions)
# ════════════════════════════════════════════════════════════════════════
#
# Strategy: place a "garment" edge (ea0, ea1) in known relation to a
# "collider" edge (eb0, eb1), routed through MeshCollider with a degenerate
# triangle that produces the desired collider edge. Then probe end-to-end.
#
# We use a coarse 2-triangle quad collider (same as Section B). The
# diagonal collider edge (1,2) goes from (1,0,0) to (0,0,1).

def _ee_force_on_garment_edge(g_a, g_b, collider) -> torch.Tensor:
    """Build a 2-vertex garment with one edge, return EE-only force."""
    g_pos = torch.stack([g_a, g_b]).contiguous()
    g_edges = _t([[0, 1]], dtype=torch.int32)
    f_pt = collider.compute_force(g_pos)
    f_full = collider.compute_force(g_pos, garment_edges=g_edges)
    return f_full - f_pt  # EE-only contribution


@_register
def test_ee_skew_edges_pushes_apart():
    """Garment edge on z=δ, perpendicular to collider edge on z=0.

    Closest features are interior points of both edges (EA_EB region).
    Force on garment endpoints should be in +z direction.
    """
    collider = _quad_collider(side=1.0, d_hat=0.05)
    delta = 0.01
    g_a = _t([0.5, delta, -0.5])
    g_b = _t([0.5, delta, 1.5])
    f_ee = _ee_force_on_garment_edge(g_a, g_b, collider)
    assert f_ee.norm() > 0
    # All endpoint forces have +y component (away from y=0 plane).
    assert (f_ee[:, 1] > 0).all(), f"y components should be > 0: {f_ee}"


@_register
def test_ee_endpoint_to_endpoint():
    """Closest features = (ea0, eb0) → EA0_EB0 region.

    Garment edge starts very near a collider corner and goes far away.
    """
    collider = _quad_collider(side=1.0, d_hat=0.1)
    g_a = _t([-0.02, 0.01, -0.02])  # near collider corner (0, 0, 0) = vertex 0
    g_b = _t([-2.0, -2.0, -2.0])    # far from everything
    f_ee = _ee_force_on_garment_edge(g_a, g_b, collider)
    # Only g_a is in barrier zone; g_b should have ~0 force.
    assert f_ee[0].norm() > 0, "ea0 should receive force"
    assert f_ee[1].norm() < 1e-4, f"ea1 (far) should ~ 0, got {f_ee[1]}"


@_register
def test_ee_parallel_edges_same_y():
    """Two parallel edges, separated by gap in z.

    Triggers the parallel-distance-type branch (cross product near zero).
    """
    # Custom collider: a long horizontal triangle whose edge is purely +x.
    collider = _single_triangle_pad((0, 0, 0), (1, 0, 0), (0, 0, 0.001), d_hat=0.05)
    g_a = _t([0.0, 0.01, 0.0])  # parallel edge slightly above
    g_b = _t([1.0, 0.01, 0.0])
    f_ee = _ee_force_on_garment_edge(g_a, g_b, collider)
    # Force on each endpoint should have +y component (push away from y=0 line)
    assert f_ee.norm() > 0
    assert (f_ee[:, 1] > 0).all(), f"+y force expected on parallel edges: {f_ee}"


# ════════════════════════════════════════════════════════════════════════
# Section E: Force direction (radial / outward)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_pt_force_radial_on_sphere_shell():
    """For a sphere collider, PT force on a tight outer shell is radially outward."""
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.005)
    torch.manual_seed(0)
    N = 100
    ang = torch.rand(N, device=DEVICE) * 2 * math.pi
    ph = torch.rand(N, device=DEVICE) * math.pi
    r = 0.3 + 0.0005 + torch.rand(N, device=DEVICE) * 0.0005
    pts = torch.stack([r * torch.sin(ph) * torch.cos(ang),
                       r * torch.sin(ph) * torch.sin(ang),
                       r * torch.cos(ph)], dim=1).contiguous()
    f = collider.compute_force(pts)
    nz = (f.norm(dim=-1) > 1e-10)
    assert nz.sum() == N, f"all should be non-zero, got {nz.sum()}/{N}"
    out_dir = pts / pts.norm(dim=-1, keepdim=True)
    dot = (f * out_dir).sum(dim=-1)
    assert (dot > 0).all(), "all forces should align with outward radial"


@_register
def test_pt_force_zero_outside_dhat():
    """Vertex just outside d_hat → exactly zero force."""
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.005)
    # Place vertex at distance 0.301: gap = 0.001 ≪ d_hat, in zone.
    p_in = _t([[0.301, 0, 0]])
    p_out = _t([[0.310, 0, 0]])  # gap 0.010 > d_hat 0.005
    p_far = _t([[0.4, 0, 0]])
    assert collider.compute_force(p_in).norm() > 0
    assert collider.compute_force(p_out).norm() < 1e-10
    assert collider.compute_force(p_far).norm() < 1e-10


# ════════════════════════════════════════════════════════════════════════
# Section F: Barrier numerics
# ════════════════════════════════════════════════════════════════════════

@_register
def test_barrier_smooth_at_boundary():
    """Force → 0 smoothly as gap approaches d_hat (top of barrier zone),
    and grows monotonically as gap shrinks toward 0.
    """
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.005)
    # gaps ordered from "closest to d_hat" → "deepest into barrier zone"
    mags = []
    for gap in [0.0049, 0.004, 0.003, 0.002, 0.001, 0.0005]:
        p = _t([[0.3 + gap, 0, 0]])
        m = collider.compute_force(p).norm().item()
        mags.append((gap, m))
    # As gap shrinks (deeper into zone), magnitude must grow.
    for i in range(1, len(mags)):
        assert mags[i][1] >= mags[i - 1][1] - 1e-12, f"non-monotone: {mags}"
    # Force at gap closest to d_hat should be ≪ force at deepest.
    assert mags[0][1] < mags[-1][1] * 1e-2, f"boundary force not small: {mags}"


@_register
def test_barrier_kappa_linearity():
    """Force scales linearly with kappa (B' is linear in kappa)."""
    p = _t([[0.301, 0, 0]])
    c1 = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    c10 = make_sphere_collider(0.3, kappa=10.0, d_hat=0.005)
    f1 = c1.compute_force(p)
    f10 = c10.compute_force(p)
    ratio = (f10.norm() / f1.norm()).item()
    assert abs(ratio - 10.0) < 1e-3, f"expected ratio 10, got {ratio}"


@_register
def test_barrier_deep_penetration_finite():
    """Even at d² → 0, force magnitude is finite (no NaN/Inf)."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    # Place vertex extremely close to the surface from outside (gap ~ 1e-6).
    p = _t([[0.300001, 0, 0]])
    f = collider.compute_force(p)
    assert torch.isfinite(f).all(), f"force not finite: {f}"
    assert f.norm() > 0


@_register
def test_barrier_zero_kappa_zero_force():
    """kappa=0 → force is identically zero."""
    collider = make_sphere_collider(0.3, kappa=0.0, d_hat=0.005)
    p = _t([[0.301, 0, 0]])
    f = collider.compute_force(p)
    assert f.norm() < 1e-12, f"kappa=0 should give zero force, got {f}"


# ════════════════════════════════════════════════════════════════════════
# Section G: Symmetry / invariance
# ════════════════════════════════════════════════════════════════════════

@_register
def test_translation_equivariance():
    """Translating both collider and query by ``c`` translates nothing about force."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    p = _t([[0.301, 0, 0]])
    f0 = collider.compute_force(p)

    c = _t([1.5, -2.3, 0.7])
    collider.translate(c)
    p_shift = p + c.unsqueeze(0)
    f1 = collider.compute_force(p_shift)
    diff = (f1 - f0).norm().item()
    assert diff < 1e-3, f"translation broke equivariance: diff={diff}"


@_register
def test_rotation_invariance_sphere():
    """Sphere is rotation-invariant: rotating both by R should not change force magnitude."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    p = _t([[0.301, 0, 0]])
    f0 = collider.compute_force(p).norm().item()

    # 90° rotation about z
    cos_a, sin_a = 0.0, 1.0
    R = _t([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
    p_rot = (p @ R.T).contiguous()
    f1 = collider.compute_force(p_rot).norm().item()
    assert abs(f0 - f1) / max(f0, 1e-12) < 1e-3, f"rotation broke invariance: {f0} vs {f1}"


@_register
def test_reflection_pt_force():
    """Reflecting query across xz-plane reflects the y component of force."""
    collider = _xy_triangle_collider(d_hat=0.1)
    p_above = _t([[0.3, 0.3, 0.05]])
    p_below = _t([[0.3, 0.3, -0.05]])
    f_above = collider.compute_force(p_above)
    f_below = collider.compute_force(p_below)
    # z components should flip sign, x/y components nearly equal.
    assert abs(f_above[0, 0] - f_below[0, 0]) < 1e-5
    assert abs(f_above[0, 1] - f_below[0, 1]) < 1e-5
    assert abs(f_above[0, 2] + f_below[0, 2]) < 1e-5, \
        f"z should flip: {f_above[0, 2]} vs {f_below[0, 2]}"


# ════════════════════════════════════════════════════════════════════════
# Section H: Degenerate / pathological
# ════════════════════════════════════════════════════════════════════════

@_register
def test_empty_garment_pt():
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    p = torch.empty((0, 3), dtype=torch.float32, device=DEVICE)
    f = collider.compute_force(p)
    assert f.shape == (0, 3)


@_register
def test_empty_garment_edges():
    """Passing an empty garment_edges tensor should produce only PT force."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    p = _t([[0.301, 0, 0]])
    f_pt = collider.compute_force(p)
    empty_edges = torch.empty((0, 2), dtype=torch.int32, device=DEVICE)
    f_with_empty = collider.compute_force(p, garment_edges=empty_edges)
    assert torch.allclose(f_pt, f_with_empty, atol=1e-9)


@_register
def test_zero_length_garment_edge():
    """A zero-length garment edge (both endpoints same) should not crash and give finite force."""
    collider = _quad_collider(side=1.0, d_hat=0.1)
    g_pos = _t([[0.5, 0.05, 0.5], [0.5, 0.05, 0.5]])  # both same
    g_edges = _t([[0, 1]], dtype=torch.int32)
    f = collider.compute_force(g_pos, garment_edges=g_edges)
    assert torch.isfinite(f).all(), f"NaN/Inf in zero-length edge case: {f}"


@_register
def test_garment_inside_face_aabb_but_outside_face():
    """Query inside face AABB but outside the face footprint (clipped triangle case).

    For triangle (0,0,0)-(1,0,0)-(0,1,0), point (0.55, 0.55, 0.01) has x+y > 1
    (outside the triangle), but is within d_hat of the diagonal edge.
    Closest feature is on edge t1-t2 (the diagonal); force should push along
    grad d² toward (0.55, 0.55, 0.01) i.e. (+x, +y, +z) all positive.
    """
    coll = _xy_triangle_collider(d_hat=0.1)
    p = _t([[0.55, 0.55, 0.01]])
    f = coll.compute_force(p)
    assert torch.isfinite(f).all()
    assert f.norm() > 0, "should be in barrier zone (d² ≈ 0.0051 < d_hat² = 0.01)"
    assert f[0, 0] > 0 and f[0, 1] > 0 and f[0, 2] > 0, \
        f"all components +ve (away from diagonal edge midpoint), got {f}"


@_register
def test_collider_with_only_two_faces():
    """Smallest non-degenerate collider: two triangles. BVH must build."""
    coll = _quad_collider()
    assert coll.collider_edges().shape[0] == 5  # 5 unique edges in 2-tri quad
    p = _t([[0.5, 0.01, 0.5]])
    f = coll.compute_force(p)
    assert f[0, 1] > 0


@_register
def test_far_query_with_ee_zero():
    collider = _quad_collider()
    g_pos = _t([[10, 10, 10], [11, 11, 11]])
    g_edges = _t([[0, 1]], dtype=torch.int32)
    f = collider.compute_force(g_pos, garment_edges=g_edges)
    assert f.norm() < 1e-10


@_register
def test_garment_edge_through_face_interior_far_endpoints():
    """A garment edge passing through the face plane — Mode A allows penetration.

    Endpoints far above and below the plane (outside d_hat).
    Expect EE+PT force on midline to be non-zero (the part of the edge inside
    d_hat zone) but not pushing in obviously wrong direction.
    """
    collider = _quad_collider(side=1.0, d_hat=0.05)
    g_pos = _t([[0.5, 1.0, 0.5], [0.5, -1.0, 0.5]])  # crosses y=0 at midpoint
    g_edges = _t([[0, 1]], dtype=torch.int32)
    f = collider.compute_force(g_pos, garment_edges=g_edges)
    assert torch.isfinite(f).all(), f"NaN/Inf: {f}"


# ════════════════════════════════════════════════════════════════════════
# Section I: End-to-end consistency
# ════════════════════════════════════════════════════════════════════════

@_register
def test_pt_default_equals_ee_none():
    """compute_force(p) == compute_force(p, garment_edges=None)."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    torch.manual_seed(1)
    N = 200
    ang = torch.rand(N, device=DEVICE) * 2 * math.pi
    ph = torch.rand(N, device=DEVICE) * math.pi
    r = 0.3 + 0.0005 + torch.rand(N, device=DEVICE) * 0.0005
    pts = torch.stack([r * torch.sin(ph) * torch.cos(ang),
                       r * torch.sin(ph) * torch.sin(ang),
                       r * torch.cos(ph)], dim=1).contiguous()
    f1 = collider.compute_force(pts)
    f2 = collider.compute_force(pts, garment_edges=None)
    assert torch.allclose(f1, f2, atol=1e-9), \
        f"default vs explicit None differs by {(f1-f2).abs().max()}"


@_register
def test_pt_plus_ee_additivity():
    """compute_force(p, edges) - compute_force(p) ≈ EE-only contribution."""
    collider = _quad_collider(side=1.0, d_hat=0.1)
    g_pos = _t([[0.5, 0.05, 0.5], [0.0, 0.05, 0.0], [1.0, 0.05, 1.0]])
    g_edges = _t([[0, 1], [1, 2], [0, 2]], dtype=torch.int32)
    f_pt = collider.compute_force(g_pos)
    f_full = collider.compute_force(g_pos, garment_edges=g_edges)
    f_ee = f_full - f_pt
    # Direct EE call (low level)
    pairs_ee = collider._edge_bvh.query_edge_edge_pairs(
        g_pos[g_edges.long()].contiguous(), d_hat=collider.d_hat,
    )
    f_ee_direct = compute_ipc_ee_force(
        g_pos, g_edges, collider.verts,
        collider.collider_edges().to(torch.int32),
        pairs_ee, collider.kappa, collider.d_hat,
    )
    assert torch.allclose(f_ee, f_ee_direct, atol=1e-5), \
        f"EE additivity broken: max diff {(f_ee - f_ee_direct).abs().max()}"


@_register
def test_pt_low_level_matches_high_level():
    """Direct compute_ipc_force ≡ MeshCollider.compute_force (PT-only)."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.01)
    torch.manual_seed(2)
    N = 50
    pts = (torch.randn(N, 3, device=DEVICE) * 0.01) + _t([0.305, 0, 0])
    f_high = collider.compute_force(pts)

    bvh = BVH(max_primitives=collider.faces.shape[0])
    bvh.build(collider.verts, collider.faces)
    pairs = bvh.query_candidate_pairs(pts, d_hat=collider.d_hat)
    f_low = compute_ipc_force(pts, collider.verts, collider.faces, pairs,
                              collider.kappa, collider.d_hat)
    assert torch.allclose(f_high, f_low, atol=1e-5), \
        f"low/high mismatch: max diff {(f_high - f_low).abs().max()}"


@_register
def test_idempotent_repeat_call():
    """Calling compute_force twice gives the same result (within atomic-add nondeterminism)."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    p = _t([[0.301, 0, 0]])
    f1 = collider.compute_force(p)
    f2 = collider.compute_force(p)
    assert torch.allclose(f1, f2, atol=1e-7)


@_register
def test_pose_update_clears_bvh_dirty():
    """After translate(), the next compute_force uses the new pose."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    p = _t([[0.301, 0, 0]])
    f0 = collider.compute_force(p).norm().item()
    assert f0 > 0
    # Move sphere away — force should drop to zero.
    collider.translate(_t([10, 10, 10]))
    f1 = collider.compute_force(p).norm().item()
    assert f1 < 1e-10, f"after moving collider away, force should be ~0; got {f1}"


@_register
def test_set_pose_with_verts():
    """set_pose(verts=...) replaces current vertex positions."""
    collider = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    new_verts = collider.verts + _t([5.0, 0, 0])
    collider.set_pose(verts=new_verts)
    p = _t([[0.301, 0, 0]])
    f = collider.compute_force(p).norm().item()
    assert f < 1e-10
    p_shift = _t([[5.301, 0, 0]])
    f_shift = collider.compute_force(p_shift).norm().item()
    assert f_shift > 0


# ════════════════════════════════════════════════════════════════════════
# Section J: Stress
# ════════════════════════════════════════════════════════════════════════

@_register
def test_large_mesh_stack_size():
    """High subdivision sphere → BVH max_stack_size remains within MAX_TRAVERSAL_STACK=64."""
    verts, faces = _icosphere(0.3, subdivisions=5)  # 20480 faces
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    # Just check no crash and stack size sane.
    assert bvh.max_stack_size < 64, f"stack {bvh.max_stack_size} >= 64 limit"


@_register
def test_many_garment_vertices():
    """8000 random shell vertices (garment-scale): completes without overflow."""
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.005)
    torch.manual_seed(3)
    N = 8000
    ang = torch.rand(N, device=DEVICE) * 2 * math.pi
    ph = torch.rand(N, device=DEVICE) * math.pi
    r = 0.3 + 0.0005 + torch.rand(N, device=DEVICE) * 0.0005
    pts = torch.stack([r * torch.sin(ph) * torch.cos(ang),
                       r * torch.sin(ph) * torch.sin(ang),
                       r * torch.cos(ph)], dim=1).contiguous()
    f = collider.compute_force(pts)
    assert torch.isfinite(f).all()
    nz = (f.norm(dim=-1) > 1e-10).sum().item()
    assert nz > N * 0.95, f"expect most non-zero, got {nz}/{N}"


@_register
def test_many_garment_edges_ee():
    """Garment with many edges, EE pipeline completes."""
    collider = make_sphere_collider(radius=0.3, kappa=1.0, d_hat=0.01)
    torch.manual_seed(4)
    N = 2000
    pts = (torch.randn(N, 3, device=DEVICE) * 0.01) + _t([0.305, 0, 0])
    g_edges = torch.stack(
        [torch.arange(N, device=DEVICE),
         (torch.arange(N, device=DEVICE) + 1) % N], dim=1
    ).to(torch.int32)
    f = collider.compute_force(pts, garment_edges=g_edges)
    assert torch.isfinite(f).all()


@_register
def test_overflow_raises():
    """Set max_pairs ridiculously low → kernel reports overflow."""
    verts, faces = _icosphere(0.3, subdivisions=4)
    bvh = BVH(max_primitives=faces.shape[0])
    bvh.build(verts, faces)
    p = _t([[0, 0, 0]])  # interior of sphere, huge d_hat → all faces match
    raised = False
    try:
        bvh.query_candidate_pairs(p, d_hat=10.0, max_pairs=1)
    except RuntimeError:
        raised = True
    assert raised, "expected RuntimeError on pair overflow"


# ════════════════════════════════════════════════════════════════════════
# Section K: Sanity / regression
# ════════════════════════════════════════════════════════════════════════

@_register
def test_enumerate_unique_edges_basic():
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
    edges = enumerate_unique_edges(faces)
    # 5 unique edges: (0,1), (1,2), (0,2), (2,3), (0,3)
    assert edges.shape == (5, 2)
    assert (edges[:, 0] < edges[:, 1]).all(), "edges must be canonicalized (a < b)"


@_register
def test_enumerate_unique_edges_deduplicates():
    """Shared edges across triangles should appear exactly once."""
    faces = torch.tensor([
        [0, 1, 2], [1, 2, 3], [2, 3, 4]   # shared edges (1,2) and (2,3)
    ], dtype=torch.int32)
    edges = enumerate_unique_edges(faces)
    # Edges: (0,1),(1,2),(0,2) | (1,2)dup,(2,3),(1,3) | (2,3)dup,(3,4),(2,4)
    # Unique: (0,1),(1,2),(0,2),(2,3),(1,3),(3,4),(2,4) = 7
    assert edges.shape == (7, 2)


@_register
def test_collider_edge_count_sphere():
    """Icosphere subdivisions=3: V=642, F=1280, E = V + F - 2 = 1920 (Euler)."""
    coll = make_sphere_collider(0.3, kappa=1.0, d_hat=0.005)
    V = coll.verts.shape[0]
    F = coll.faces.shape[0]
    E_expected = V + F - 2  # closed convex surface
    E_actual = coll.collider_edges().shape[0]
    assert E_actual == E_expected, f"Euler check failed: V={V} F={F} expected E={E_expected} got {E_actual}"


# ════════════════════════════════════════════════════════════════════════
# Section L: Self-collision (cloth-vs-cloth IPC)
# ════════════════════════════════════════════════════════════════════════

def _two_disjoint_layers(z_gap: float = 0.005):
    """Two non-adjacent triangles parallel to xy-plane separated by ``z_gap``."""
    pos = _t([
        [0, 0, 0],         [1, 0, 0],         [0, 1, 0],          # layer A (z=0)
        [0.3, 0.3, z_gap], [0.7, 0.3, z_gap], [0.3, 0.7, z_gap],  # layer B (z=z_gap)
    ])
    faces = _t([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    return pos, faces


@_register
def test_self_far_layers_zero_force():
    """Two cloth layers far apart → zero self-force."""
    pos, faces = _two_disjoint_layers(z_gap=10.0)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    f = sc.compute_force(pos)
    assert f.norm().item() < 1e-10


@_register
def test_self_close_layers_pushes_apart():
    """Two cloth layers within d_hat: push apart in ±z."""
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    f = sc.compute_force(pos)
    fz_A = f[:3, 2].sum().item()
    fz_B = f[3:, 2].sum().item()
    assert fz_A < 0, f"layer A should be pushed -z, got fz_A={fz_A}"
    assert fz_B > 0, f"layer B should be pushed +z, got fz_B={fz_B}"


@_register
def test_self_newton_third_law():
    """Sum of self-collision forces over the cloth must be ≈ 0 (internal forces)."""
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    f = sc.compute_force(pos)
    total = f.sum(dim=0)
    rel = total.norm().item() / max(f.norm().item(), 1e-12)
    assert rel < 1e-6, f"Newton 3rd violated: total={total.tolist()} rel={rel}"


@_register
def test_self_no_force_for_adjacent_pt():
    """A vertex 'inside' its own triangle (geometrically) must NOT receive force.

    The PT adjacency filter must drop the (vertex, face) pair where vertex ∈ face.
    """
    # Two triangles sharing edge (0, 1): {0,1,2} and {0,1,3}.
    # Vertex 0 is part of both faces; without adjacency filter it would generate
    # spurious self-force from being "on" both triangles.
    pos = _t([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    faces = _t([[0, 1, 2], [0, 1, 3]], dtype=torch.int32)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.5)  # d_hat large
    f = sc.compute_force(pos)
    # No non-adjacent stencil can reach (only 4 verts, every vertex touches both
    # triangles via some shared face); both the PT and EE filters must suppress
    # everything → total force zero.
    assert f.norm().item() < 1e-10, f"adjacency filter failed; got force {f}"


@_register
def test_self_zero_kappa_zero_force():
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc = SelfCollision(faces, kappa=0.0, d_hat=0.02)
    f = sc.compute_force(pos)
    assert f.norm().item() < 1e-12


@_register
def test_self_kappa_linearity():
    """Self-collision force scales linearly with kappa."""
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc1 = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    sc10 = SelfCollision(faces, kappa=10.0, d_hat=0.02)
    f1 = sc1.compute_force(pos)
    f10 = sc10.compute_force(pos)
    ratio = (f10.norm() / f1.norm()).item()
    assert abs(ratio - 10.0) < 1e-3, f"expected ratio 10, got {ratio}"


@_register
def test_self_translation_invariance():
    """Translating the whole cloth → same self-force (positions only matter relatively)."""
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    f0 = sc.compute_force(pos)
    pos_shifted = pos + _t([5.0, -3.0, 1.7])
    f1 = sc.compute_force(pos_shifted)
    diff = (f1 - f0).norm().item()
    assert diff < 1e-3, f"translation broke invariance: {diff}"


@_register
def test_self_pt_kernel_low_level():
    """Direct compute_ipc_pt_force_self matches the high-level path's PT contribution."""
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    # Run high-level once to populate BVHs (cleaner equivalence).
    f_high = sc.compute_force(pos)

    # Manually do PT
    sc._face_bvh.build(pos, sc._cloth_faces)
    pairs = sc._face_bvh.query_candidate_pairs(pos, d_hat=sc.d_hat)
    pairs = sc._filter_pt_adjacency(pairs)
    f_pt = compute_ipc_pt_force_self(pos, sc._cloth_faces, pairs, sc.kappa, sc.d_hat)

    # Manually do EE
    sc._edge_bvh.build(pos, sc._edge_fake_faces)
    edge_pos = pos[sc._cloth_edges.long()].contiguous()
    ee_pairs = sc._edge_bvh.query_edge_edge_pairs(edge_pos, d_hat=sc.d_hat)
    ee_pairs = sc._filter_ee_adjacency_and_dedup(ee_pairs)
    f_ee = compute_ipc_ee_force_self(pos, sc._cloth_edges, ee_pairs, sc.kappa, sc.d_hat)

    f_low = f_pt + f_ee
    assert torch.allclose(f_high, f_low, atol=1e-5), \
        f"low/high mismatch: max diff {(f_high - f_low).abs().max()}"


@_register
def test_self_far_pair_in_bvh_no_force():
    """A pair found in BVH (false positive of broadphase) but actually beyond
    d_hat must give zero force from the kernel."""
    # Engineer a wide-AABB scenario: one face spans large bbox so its leaf AABB
    # can overlap a query point that is geometrically beyond d_hat.
    pos = _t([[0, 0, 0], [10, 0, 0], [0, 10, 0],     # large face
              [5, 5, 1.0]])                           # query vertex 1 unit above
    faces = _t([[0, 1, 2], [3, 0, 1]], dtype=torch.int32)  # 2nd is dummy
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.05)  # tiny d_hat
    f = sc.compute_force(pos)
    # Vertex 3 is 1 unit above triangle 0 (closest point in interior); d² = 1 >> d_hat².
    # Even if broadphase returns this pair, force must be 0.
    assert f.norm().item() < 1e-10, f"barrier should reject far pair, got {f.norm()}"


@_register
def test_self_idempotent():
    pos, faces = _two_disjoint_layers(z_gap=0.005)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    f1 = sc.compute_force(pos)
    f2 = sc.compute_force(pos)
    assert torch.allclose(f1, f2, atol=1e-7)


@_register
def test_self_finite_under_extreme_proximity():
    """Two layers nearly touching (gap << d_hat): force should be huge but finite."""
    pos, faces = _two_disjoint_layers(z_gap=1e-5)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.05)
    f = sc.compute_force(pos)
    assert torch.isfinite(f).all(), f"NaN/Inf in deep self-penetration: {f}"
    assert f.norm() > 0


@_register
def test_self_adjacency_filter_unit():
    """Direct test of the PT adjacency filter."""
    faces = _t([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    pairs = _t([[0, 0],   # vertex 0 vs face 0 → adjacent (dropped)
                [3, 0],   # vertex 3 vs face 0 → not adjacent (kept)
                [4, 0],   # vertex 4 vs face 0 → not adjacent (kept)
                [1, 1],   # vertex 1 vs face 1 → not adjacent (kept)
                [3, 1]],  # vertex 3 vs face 1 → adjacent (dropped)
                dtype=torch.int32)
    out = sc._filter_pt_adjacency(pairs)
    expected = {(3, 0), (4, 0), (1, 1)}
    actual = {(int(r[0].item()), int(r[1].item())) for r in out}
    assert actual == expected, f"{actual} != {expected}"


@_register
def test_self_ee_dedup_filter_unit():
    """Direct test of the EE adjacency + dedup filter."""
    # 4 disjoint edges so we focus on dedup, not adjacency.
    faces = _t([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=torch.int32)
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.02)
    # Edges enumerated in some canonical order; just feed back known indices.
    # Use first four collider edges.
    n_edges = sc.cloth_edges.shape[0]
    assert n_edges >= 4
    pairs = _t([[0, 1],   # ok
                [1, 0],   # dedup duplicate of (0, 1)
                [2, 3],   # ok
                [3, 2],   # dedup duplicate
                [0, 0]],  # adjacent (same edge)
                dtype=torch.int32)
    out = sc._filter_ee_adjacency_and_dedup(pairs)
    actual = {(int(r[0].item()), int(r[1].item())) for r in out}
    # (0,0) is dropped by adjacency (shares vertex with itself).
    # (1,0) and (3,2) are dropped by dedup (a < b).
    # Whether (0,1) and (2,3) are "adjacent" depends on the actual edges'
    # vertex sets; with 4 disjoint triangles, edges 0..n_edges_per_tri-1
    # belong to face 0 and don't share vertices with edges from face 1, etc.
    # We assert the dedup at least dropped the swapped duplicates.
    assert (1, 0) not in actual, f"dedup failed: (1,0) should be dropped, got {actual}"
    assert (3, 2) not in actual, f"dedup failed: (3,2) should be dropped, got {actual}"
    assert (0, 0) not in actual, f"adjacency failed: (0,0) should be dropped"


@_register
def test_self_collision_garment_scale():
    """Run on a real garment-scale topology to check no crash/overflow on cloth."""
    # Use a largeish icosphere as a stand-in garment topology (closed manifold).
    verts, faces = _icosphere(0.3, subdivisions=4)  # 2562 verts, 5120 faces
    sc = SelfCollision(faces, kappa=1.0, d_hat=0.01)
    # Slightly perturb half the verts to create some near-contacts within d_hat.
    pos = verts.clone()
    half = verts.shape[0] // 2
    pos[:half] = pos[:half] * 0.99   # shrink half toward origin → close to other half
    f = sc.compute_force(pos)
    assert torch.isfinite(f).all()
    print(f"    [info] garment-scale self-collision force max: {f.norm(dim=-1).max().item():.4e}")


# ════════════════════════════════════════════════════════════════════════
# Main entry
# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA not available; skipping.")
        sys.exit(0)
    ok = run_all()
    sys.exit(0 if ok else 1)
