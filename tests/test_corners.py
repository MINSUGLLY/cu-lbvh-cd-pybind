"""Corner-case tests for the cucollide collision-DETECTION API.

Detection only: BVH broadphase + point-triangle / edge-edge / face-side
distances + signed distance. No forces, no self-collision, no simulation.

Dual entry style:
  * Run as a script:  ``python tests/test_corners.py``
    (runs every registered test, prints PASS/FAIL, exits nonzero on failure).
  * Collect with pytest: every module-level ``test_*`` function is a test.
    ``conftest.py`` skips the whole suite when CUDA is unavailable; ``__main__``
    guards the same way.

Geometry is analytically known (axis-aligned quads in a plane, a unit-radius
icosphere, unit-distance offsets) and tolerances are generous (atol ~1e-4 for
float32), so assertions are geometrically obvious rather than tightly numeric.

Layout:
    A. enumerate_unique_edges     — dedup / canonicalization
    B. BVH                        — build, scene_aabb, PT + EE candidate pairs
    C. MeshCollider construction  — validation + sphere factory
    D. query_distance             — unsigned point->mesh distance + sentinel
    E. query_signed_distance      — inside/outside/no-candidate on an icosphere
    F. query_edge_distance        — edge->mesh-edge distance + sentinel
    G. query_face_distance        — this-mesh vertex -> query face + sentinel
    H. pose                       — set_pose / translate / verts override
    I. degenerate / empty         — far queries all-sentinel, empty inputs
"""

from __future__ import annotations

import math
import sys
import traceback

import torch

from cucollide import (
    BVH,
    MeshCollider,
    enumerate_unique_edges,
    compute_pt_dmin,
    compute_ee_dmin,
)


DEVICE = "cuda"
ATOL = 1e-4


# ──────────────────────────── helpers ────────────────────────────

def _t(data, dtype=torch.float32, device=DEVICE):
    return torch.tensor(data, dtype=dtype, device=device).contiguous()


def _quad(side: float = 1.0):
    """Two-triangle quad in the y=0 plane spanning [0, side] x [0, side].

    Returns (verts[4,3] f32 cuda, faces[2,3] i32 cuda). Face normals point +y
    with this CCW winding (used only for signed-distance-adjacent reasoning).
    """
    v = _t([[0.0, 0.0, 0.0],
            [side, 0.0, 0.0],
            [0.0, 0.0, side],
            [side, 0.0, side]])
    f = _t([[0, 1, 2], [1, 3, 2]], dtype=torch.int32)
    return v, f


def _quad_collider(side: float = 1.0) -> MeshCollider:
    v, f = _quad(side)
    return MeshCollider(v, f)


def _icosphere(radius: float, subdivisions: int = 3):
    """Unit-ish icosphere (closed, CCW/outward-wound) as (verts, faces)."""
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return _t(m.vertices), _t(m.faces, dtype=torch.int32)


# ──────────────────────────── runner ────────────────────────────

_REGISTRY = []


def _register(fn):
    _REGISTRY.append(fn)
    return fn


def run_all() -> bool:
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
# Section A: enumerate_unique_edges
# ════════════════════════════════════════════════════════════════════════

@_register
def test_enumerate_unique_edges_quad_has_five():
    """A 2-triangle quad has exactly 5 unique undirected edges (4 sides + 1 diagonal)."""
    _, faces = _quad()
    edges = enumerate_unique_edges(faces)
    assert edges.shape == (5, 2), f"expected [5, 2], got {tuple(edges.shape)}"
    assert (edges[:, 0] < edges[:, 1]).all(), "edges must be canonical (a < b)"
    # No duplicate rows.
    uniq = torch.unique(edges, dim=0)
    assert uniq.shape[0] == edges.shape[0], "edges must be deduplicated"


@_register
def test_enumerate_unique_edges_dedup_shared():
    """Shared edges across triangles appear exactly once; result is sorted a<b."""
    faces = _t([[0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=torch.int32)
    edges = enumerate_unique_edges(faces)
    # (0,1),(1,2),(0,2),(2,3),(1,3),(3,4),(2,4) = 7 unique.
    assert edges.shape == (7, 2), f"expected [7, 2], got {tuple(edges.shape)}"
    assert (edges[:, 0] < edges[:, 1]).all(), "edges must be canonical (a < b)"


# ════════════════════════════════════════════════════════════════════════
# Section B: BVH broadphase
# ════════════════════════════════════════════════════════════════════════

@_register
def test_bvh_scene_aabb_bounds_quad():
    """scene_aabb must bound the quad [0,1] x {0} x [0,1] (with builder margin)."""
    v, f = _quad(side=1.0)
    bvh = BVH(max_primitives=f.shape[0])
    bvh.build(v, f)
    aabb = bvh.scene_aabb().tolist()  # (minx,miny,minz, maxx,maxy,maxz)
    lo = aabb[:3]
    hi = aabb[3:]
    # Lower bound must be <= mesh min, upper >= mesh max (small margin allowed).
    assert lo[0] <= 0.0 + ATOL and lo[2] <= 0.0 + ATOL, f"lo too high: {lo}"
    assert hi[0] >= 1.0 - ATOL and hi[2] >= 1.0 - ATOL, f"hi too low: {hi}"
    # y extent brackets the plane y=0.
    assert lo[1] <= 0.0 + ATOL and hi[1] >= 0.0 - ATOL, f"y bounds: {lo}, {hi}"


@_register
def test_bvh_candidate_pairs_near_point_finds_face():
    """A point just above the quad returns >=1 candidate face; a far point returns none."""
    v, f = _quad(side=1.0)
    bvh = BVH(max_primitives=f.shape[0])
    bvh.build(v, f)
    near = _t([[0.5, 0.01, 0.5]])  # just above the quad center
    far = _t([[10.0, 10.0, 10.0]])
    near_pairs = bvh.query_candidate_pairs(near, radius=0.05)
    far_pairs = bvh.query_candidate_pairs(far, radius=0.05)
    assert near_pairs.shape[0] >= 1, "expected at least one candidate near the quad"
    # All returned candidates must reference the single query point (idx 0).
    if near_pairs.shape[0] > 0:
        assert (near_pairs[:, 0] == 0).all(), "point_idx column should be 0"
        assert near_pairs[:, 1].max() < f.shape[0], "face_idx out of range"
    assert far_pairs.shape[0] == 0, f"far point should match nothing, got {far_pairs.shape[0]}"


@_register
def test_bvh_candidate_pairs_empty_query():
    """Empty query point set yields an empty [0, 2] result (no crash)."""
    v, f = _quad(side=1.0)
    bvh = BVH(max_primitives=f.shape[0])
    bvh.build(v, f)
    empty = torch.empty((0, 3), dtype=torch.float32, device=DEVICE)
    pairs = bvh.query_candidate_pairs(empty, radius=0.1)
    assert pairs.shape == (0, 2), f"expected [0, 2], got {tuple(pairs.shape)}"


@_register
def test_bvh_edge_edge_pairs_overlap():
    """An edge crossing near the quad's edges yields >=1 EE candidate; a far edge yields none.

    The quad's edge BVH is built over the mesh's 5 unique edges (encoded as
    degenerate faces). We query it directly via a MeshCollider's edge BVH.
    """
    coll = _quad_collider(side=1.0)
    # Force the edge BVH to build (built lazily on first query).
    coll._ensure_edge_bvh()  # test-only: exercise the edge BVH directly
    ebvh = coll._edge_bvh
    assert ebvh is not None, "quad should have an edge BVH (5 >= 2 edges)"
    # Query edge lying just above the y=0 plane, crossing the quad footprint.
    near_edge = _t([[[0.5, 0.005, -0.1], [0.5, 0.005, 1.1]]])  # [1, 2, 3]
    far_edge = _t([[[9.0, 9.0, 9.0], [9.0, 9.0, 10.0]]])
    near_pairs = ebvh.query_edge_edge_pairs(near_edge, radius=0.05)
    far_pairs = ebvh.query_edge_edge_pairs(far_edge, radius=0.05)
    assert near_pairs.shape[0] >= 1, "expected EE candidates for the crossing edge"
    assert far_pairs.shape[0] == 0, f"far edge should match nothing, got {far_pairs.shape[0]}"


# ════════════════════════════════════════════════════════════════════════
# Section C: MeshCollider construction validation + factories
# ════════════════════════════════════════════════════════════════════════

@_register
def test_construct_rejects_bad_verts_shape():
    """verts must be [V, 3]; a [V, 2] tensor raises ValueError."""
    bad_v = _t([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    _, f = _quad()
    raised = False
    try:
        MeshCollider(bad_v, f)
    except ValueError:
        raised = True
    assert raised, "expected ValueError for [V, 2] verts"


@_register
def test_construct_rejects_bad_faces_shape():
    """faces must be [F, 3]; a [F, 4] tensor raises ValueError."""
    v, _ = _quad()
    bad_f = _t([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32)
    raised = False
    try:
        MeshCollider(v, bad_f)
    except ValueError:
        raised = True
    assert raised, "expected ValueError for [F, 4] faces"


@_register
def test_construct_rejects_single_face():
    """F must be >= 2 (BVH requirement); a single face raises ValueError."""
    v = _t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    f = _t([[0, 1, 2]], dtype=torch.int32)
    raised = False
    try:
        MeshCollider(v, f)
    except ValueError:
        raised = True
    assert raised, "expected ValueError for F < 2"


@_register
def test_construct_rejects_out_of_range_index():
    """Face index >= V raises ValueError (out-of-range guard)."""
    v, _ = _quad()  # 4 verts
    bad_f = _t([[0, 1, 2], [1, 3, 99]], dtype=torch.int32)  # 99 out of range
    raised = False
    try:
        MeshCollider(v, bad_f)
    except ValueError:
        raised = True
    assert raised, "expected ValueError for out-of-range face index"


@_register
def test_collider_from_icosphere_builds():
    """MeshCollider over an icosphere mesh builds a valid closed collider."""
    coll = MeshCollider(*_icosphere(radius=1.0))
    assert coll.verts.shape[1] == 3, "verts must be [V, 3]"
    assert coll.faces.shape[1] == 3, "faces must be [F, 3]"
    assert coll.faces.shape[0] >= 2, "sphere must have >= 2 faces"
    assert coll.mesh_edges().shape[1] == 2, "mesh_edges must be [E, 2]"


# ════════════════════════════════════════════════════════════════════════
# Section D: query_distance (unsigned point -> mesh)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_query_distance_height_above_face():
    """A point at height h directly above the horizontal quad returns ~h."""
    coll = _quad_collider(side=1.0)
    h = 0.02
    p = _t([[0.5, h, 0.5]])  # above the quad center, in the +y direction
    d = coll.query_distance(p, r_search=0.05)
    assert d.shape == (1,), f"expected [1], got {tuple(d.shape)}"
    assert abs(float(d[0]) - h) < ATOL, f"expected ~{h}, got {float(d[0])}"


@_register
def test_query_distance_on_surface_is_zero():
    """A point lying on the quad surface has distance ~0."""
    coll = _quad_collider(side=1.0)
    p = _t([[0.5, 0.0, 0.5]])  # on the face
    d = coll.query_distance(p, r_search=0.05)
    assert float(d[0]) < ATOL, f"expected ~0 on surface, got {float(d[0])}"


@_register
def test_query_distance_far_returns_sentinel():
    """A point beyond r_search returns exactly the r_search sentinel."""
    coll = _quad_collider(side=1.0)
    r_search = 0.05
    p = _t([[0.5, 10.0, 0.5]])  # way above r_search
    d = coll.query_distance(p, r_search=r_search)
    assert abs(float(d[0]) - r_search) < ATOL, \
        f"expected sentinel {r_search}, got {float(d[0])}"


# ════════════════════════════════════════════════════════════════════════
# Section E: query_signed_distance (closed CCW icosphere)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_signed_distance_inside_is_negative():
    """A point at radius r < R inside a closed icosphere has sd < 0 and outward
    (roughly +radial) normal at the query location."""
    R = 1.0
    v, f = _icosphere(radius=R, subdivisions=3)
    coll = MeshCollider(v, f)
    r_search = 0.5  # large so a face is found near the shell
    # Point on +x axis just inside the shell.
    p = _t([[R - 0.05, 0.0, 0.0]])
    sd, normal, face_id = coll.query_signed_distance(p, r_search=r_search)
    assert int(face_id[0]) >= 0, "expected a candidate face inside r_search"
    assert float(sd[0]) < 0.0, f"inside point should have sd < 0, got {float(sd[0])}"
    # Outward normal should point roughly +x (radially outward) at this location.
    assert float(normal[0, 0]) > 0.0, f"outward normal should be ~+x, got {normal[0].tolist()}"


@_register
def test_signed_distance_outside_is_positive():
    """A point at radius r > R (within r_search) has sd > 0."""
    R = 1.0
    v, f = _icosphere(radius=R, subdivisions=3)
    coll = MeshCollider(v, f)
    r_search = 0.5
    p = _t([[R + 0.05, 0.0, 0.0]])  # just outside the shell on +x
    sd, normal, face_id = coll.query_signed_distance(p, r_search=r_search)
    assert int(face_id[0]) >= 0, "expected a candidate face inside r_search"
    assert float(sd[0]) > 0.0, f"outside point should have sd > 0, got {float(sd[0])}"


@_register
def test_signed_distance_no_candidate_is_inf():
    """A point with no face within r_search returns (+inf, (0,0,0), -1)."""
    R = 1.0
    v, f = _icosphere(radius=R, subdivisions=3)
    coll = MeshCollider(v, f)
    p = _t([[10.0, 10.0, 10.0]])  # nowhere near the shell
    sd, normal, face_id = coll.query_signed_distance(p, r_search=0.05)
    assert int(face_id[0]) == -1, f"expected face_id -1, got {int(face_id[0])}"
    assert math.isinf(float(sd[0])) and float(sd[0]) > 0, \
        f"expected +inf sentinel, got {float(sd[0])}"
    assert torch.allclose(normal[0], torch.zeros(3, device=DEVICE), atol=ATOL), \
        f"expected zero normal, got {normal[0].tolist()}"


# ════════════════════════════════════════════════════════════════════════
# Section F: query_edge_distance (edge -> mesh edge)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_query_edge_distance_close_edge_finite():
    """A query edge close to the quad's edges returns a finite distance below the sentinel."""
    coll = _quad_collider(side=1.0)
    r_search = 0.1
    # Query edge parallel to and slightly above the quad edge from (0,0,0)-(1,0,0).
    edge_points = _t([[0.0, 0.02, 0.0], [1.0, 0.02, 0.0]])  # [P, 3]
    edges = _t([[0, 1]], dtype=torch.int32)                 # [E, 2]
    d = coll.query_edge_distance(edge_points, edges, r_search=r_search)
    assert d.shape == (1,), f"expected [1], got {tuple(d.shape)}"
    assert torch.isfinite(d).all(), f"distance must be finite, got {d.tolist()}"
    assert float(d[0]) < r_search - 1e-6, \
        f"close edge should be below sentinel {r_search}, got {float(d[0])}"
    # The closest mesh edge is ~0.02 away (parallel offset in +y).
    assert abs(float(d[0]) - 0.02) < ATOL, f"expected ~0.02, got {float(d[0])}"


@_register
def test_query_edge_distance_far_edge_sentinel():
    """A query edge far from every mesh edge returns the r_search sentinel."""
    coll = _quad_collider(side=1.0)
    r_search = 0.05
    edge_points = _t([[10.0, 10.0, 10.0], [11.0, 10.0, 10.0]])
    edges = _t([[0, 1]], dtype=torch.int32)
    d = coll.query_edge_distance(edge_points, edges, r_search=r_search)
    assert abs(float(d[0]) - r_search) < ATOL, \
        f"expected sentinel {r_search}, got {float(d[0])}"


# ════════════════════════════════════════════════════════════════════════
# Section G: query_face_distance (this-mesh vertex -> query face)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_query_face_distance_near_face():
    """A query face placed just above one of this mesh's vertices yields a small distance."""
    coll = _quad_collider(side=1.0)  # verts include (0,0,0), (1,0,0), (0,0,1), (1,0,1)
    r_search = 0.1
    # A 2-triangle query quad hovering h above the y=0 plane, over the mesh footprint.
    h = 0.02
    qv = _t([[0.0, h, 0.0], [1.0, h, 0.0], [0.0, h, 1.0], [1.0, h, 1.0]])
    qf = _t([[0, 1, 2], [1, 3, 2]], dtype=torch.int32)
    d = coll.query_face_distance(qv, qf, r_search=r_search)
    assert d.shape == (2,), f"expected [2], got {tuple(d.shape)}"
    assert torch.isfinite(d).all(), f"distances must be finite, got {d.tolist()}"
    # This mesh's coplanar corner verts sit ~h below each query face.
    assert float(d.min()) < r_search - 1e-6, \
        f"a query face should be within r_search, got {d.tolist()}"
    assert abs(float(d.min()) - h) < ATOL, f"expected ~{h}, got {float(d.min())}"


@_register
def test_query_face_distance_far_sentinel():
    """A query mesh far away yields the r_search sentinel for every query face."""
    coll = _quad_collider(side=1.0)
    r_search = 0.05
    qv = _t([[10.0, 10.0, 10.0], [11.0, 10.0, 10.0],
             [10.0, 11.0, 10.0], [11.0, 11.0, 10.0]])
    qf = _t([[0, 1, 2], [1, 3, 2]], dtype=torch.int32)
    d = coll.query_face_distance(qv, qf, r_search=r_search)
    assert torch.allclose(d, torch.full_like(d, r_search), atol=ATOL), \
        f"expected all-sentinel {r_search}, got {d.tolist()}"


# ════════════════════════════════════════════════════════════════════════
# Section H: pose (set_pose / translate / verts override)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_translate_shifts_distances():
    """translate(c) moves the mesh so a point tracking the shift keeps its distance."""
    coll = _quad_collider(side=1.0)
    h = 0.02
    p0 = _t([[0.5, h, 0.5]])
    d0 = coll.query_distance(p0, r_search=0.05)
    assert abs(float(d0[0]) - h) < ATOL, f"baseline distance ~{h}, got {float(d0[0])}"

    c = _t([2.0, 3.0, -1.0])
    coll.translate(c)
    # Point shifted by the same translation should keep the same distance ~h.
    p1 = p0 + c.unsqueeze(0)
    d1 = coll.query_distance(p1, r_search=0.05)
    assert abs(float(d1[0]) - h) < ATOL, f"after translate expected ~{h}, got {float(d1[0])}"
    # The original (un-shifted) point is now far → sentinel.
    d_orig = coll.query_distance(p0, r_search=0.05)
    assert abs(float(d_orig[0]) - 0.05) < ATOL, \
        f"un-shifted point should hit sentinel, got {float(d_orig[0])}"


@_register
def test_set_pose_transform_translation():
    """set_pose(transform=T) with a pure-translation 4x4 shifts distances predictably."""
    coll = _quad_collider(side=1.0)
    h = 0.02
    p0 = _t([[0.5, h, 0.5]])
    shift = _t([1.0, 0.0, 1.0])
    T = torch.eye(4, dtype=torch.float32, device=DEVICE)
    T[:3, 3] = shift
    coll.set_pose(transform=T)
    p1 = p0 + shift.unsqueeze(0)
    d1 = coll.query_distance(p1, r_search=0.05)
    assert abs(float(d1[0]) - h) < ATOL, f"expected ~{h} after transform, got {float(d1[0])}"


@_register
def test_set_pose_verts_override():
    """set_pose(verts=...) replaces vertex positions; distances follow the new verts."""
    coll = _quad_collider(side=1.0)
    shift = _t([5.0, 0.0, 0.0])
    new_verts = coll.verts + shift.unsqueeze(0)
    coll.set_pose(verts=new_verts)
    # Old location is far now.
    p_old = _t([[0.5, 0.02, 0.5]])
    d_old = coll.query_distance(p_old, r_search=0.05)
    assert abs(float(d_old[0]) - 0.05) < ATOL, f"old spot should be sentinel, got {float(d_old[0])}"
    # New location (shifted) has the expected height.
    p_new = _t([[5.5, 0.02, 0.5]])
    d_new = coll.query_distance(p_new, r_search=0.05)
    assert abs(float(d_new[0]) - 0.02) < ATOL, f"expected ~0.02 at new spot, got {float(d_new[0])}"


@_register
def test_set_pose_requires_exactly_one_arg():
    """set_pose with both args or neither raises ValueError."""
    coll = _quad_collider(side=1.0)
    T = torch.eye(4, dtype=torch.float32, device=DEVICE)
    verts = coll.verts.clone()

    raised_both = False
    try:
        coll.set_pose(transform=T, verts=verts)
    except ValueError:
        raised_both = True
    assert raised_both, "set_pose with both args should raise"

    raised_none = False
    try:
        coll.set_pose()
    except ValueError:
        raised_none = True
    assert raised_none, "set_pose with neither arg should raise"


# ════════════════════════════════════════════════════════════════════════
# Section I: degenerate / empty
# ════════════════════════════════════════════════════════════════════════

@_register
def test_all_far_points_all_sentinel():
    """A batch of far points all return the r_search sentinel distance."""
    coll = _quad_collider(side=1.0)
    r_search = 0.05
    pts = _t([[10.0, 10.0, 10.0],
              [-5.0, 5.0, 3.0],
              [0.5, 8.0, 0.5]])
    d = coll.query_distance(pts, r_search=r_search)
    assert d.shape == (3,), f"expected [3], got {tuple(d.shape)}"
    assert torch.allclose(d, torch.full_like(d, r_search), atol=ATOL), \
        f"expected all-sentinel {r_search}, got {d.tolist()}"


@_register
def test_empty_points_query_distance():
    """query_distance on an empty point set returns an empty [0] tensor (no crash)."""
    coll = _quad_collider(side=1.0)
    empty = torch.empty((0, 3), dtype=torch.float32, device=DEVICE)
    d = coll.query_distance(empty, r_search=0.05)
    assert d.shape == (0,), f"expected [0], got {tuple(d.shape)}"


@_register
def test_collider_candidate_pairs_far_empty():
    """MeshCollider.query_candidate_pairs for a far point returns empty [0, 2]."""
    coll = _quad_collider(side=1.0)
    far = _t([[10.0, 10.0, 10.0]])
    pairs = coll.query_candidate_pairs(far, radius=0.05)
    assert pairs.shape == (0, 2), f"expected [0, 2], got {tuple(pairs.shape)}"


# ════════════════════════════════════════════════════════════════════════
# Section K: regressions for fixed correctness issues (C4 / M3 / M4 / M6)
# ════════════════════════════════════════════════════════════════════════

@_register
def test_regression_c4_near_parallel_edges():
    """C4: near-parallel, genuinely-separated edges must not report distance ~0.

    The closest approach is interior-interior; the old absolute parallel guard in
    line_line_distance_sq returned 0 for this window instead of the perpendicular
    (point-to-line) distance.
    """
    L, sep = 5e-3, 1e-4
    q_pos = _t([[0.2 * L, sep, 0.0], [0.8 * L, sep, 1e-7]])
    q_edge = _t([[0, 1]], dtype=torch.int32)
    m_pos = _t([[0.0, 0.0, 0.0], [L, 0.0, 0.0]])
    m_edge = _t([[0, 1]], dtype=torch.int32)
    d = compute_ee_dmin(q_pos, q_edge, m_pos, m_edge,
                        _t([[0, 0]], dtype=torch.int32), 1, 1.0).item()
    assert abs(d - sep) < 0.5 * sep, f"C4: near-parallel EE distance {d} (expected ~{sep})"


@_register
def test_regression_m3_sliver_triangle():
    """M3: a sliver triangle must not report a spurious 0 point-triangle distance."""
    mv = _t([[0, 0, 0], [1, 0, 0], [0.5, 1e-9, 0]])   # area ~5e-10 (near-zero)
    mf = _t([[0, 1, 2]], dtype=torch.int32)
    p = _t([[0.5, 3e-10, 0.3]])                        # ~0.3 above the sliver
    d = compute_pt_dmin(p, mv, mf, _t([[0, 0]], dtype=torch.int32), 1, 10.0).item()
    assert abs(d - 0.3) < 0.05, f"M3: sliver PT distance {d} (expected ~0.3, not 0)"


@_register
def test_regression_m4_zero_length_edge():
    """M4: a zero-length query edge clamps to the segment, not the infinite line."""
    q_pos = _t([[2.0, 0.0, 0.1], [2.0, 0.0, 0.1]])     # both endpoints equal → a point
    q_edge = _t([[0, 1]], dtype=torch.int32)
    m_pos = _t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])     # segment along x in [0, 1]
    m_edge = _t([[0, 1]], dtype=torch.int32)
    d = compute_ee_dmin(q_pos, q_edge, m_pos, m_edge,
                        _t([[0, 0]], dtype=torch.int32), 1, 10.0).item()
    true = math.sqrt(1.0 + 0.01)                       # distance to endpoint (1,0,0)
    assert abs(d - true) < 0.02, f"M4: zero-length edge distance {d} (expected ~{true}, not 0.1)"


@_register
def test_regression_m6_signed_distance_near_vertex():
    """M6: signed-distance magnitude/normal near a vertex match the exact closest feature."""
    # Triangle in z=0 + a far dummy triangle (F >= 2). The query point sits off to
    # the side so its closest feature is the vertex (1,0,0), not the interior.
    v = _t([[0, 0, 0], [1, 0, 0], [0, 1, 0],
            [10, 10, 10], [11, 10, 10], [10, 11, 10]])
    f = _t([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    coll = MeshCollider(v, f)
    p = _t([[2.0, 0.0, 0.1]])
    d = coll.query_distance(p, r_search=5.0).item()
    sd, n, fid = coll.query_signed_distance(p, r_search=5.0)
    true = math.sqrt(1.0 + 0.01)                       # ≈ 1.005, NOT the 0.1 plane distance
    assert abs(d - true) < 0.02, f"unsigned distance {d} (expected ~{true})"
    assert abs(abs(sd.item()) - true) < 0.05, \
        f"M6: signed magnitude {abs(sd.item())} != exact {true} (plane distance would be ~0.1)"
    assert sd.item() > 0, "point is outside → signed distance should be positive"
    assert n[0, 0].item() > 0.5, \
        f"M6: normal {n[0].tolist()} should point toward the closest point (+x), not the face normal (+z)"


# ════════════════════════════════════════════════════════════════════════
# pytest collection: expose registered tests as module-level test_* functions
# ════════════════════════════════════════════════════════════════════════
#
# Every test above is defined at module scope with a ``test_`` prefix, so pytest
# collects them directly. The ``@_register`` decorator returns the function
# unchanged, so both the script runner (``run_all``) and pytest see the same set.


# ════════════════════════════════════════════════════════════════════════
# Main entry
# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA not available; skipping.")
        sys.exit(0)
    ok = run_all()
    sys.exit(0 if ok else 1)
