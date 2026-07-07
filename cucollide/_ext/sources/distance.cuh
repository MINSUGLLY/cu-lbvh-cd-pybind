// Distance primitives for collision detection (point-triangle, edge-edge).
// Self-contained: depends only on cuda_common.cuh.
//
// Returns SQUARED Euclidean distances (d^2). Two stencil families:
//   * Point-Triangle (PT): closest feature is one of T0/T1/T2 (vertex),
//                          E0/E1/E2 (edge), or T (triangle interior).
//   * Edge-Edge   (EE):    closest feature is one of EA{0,1}_EB{0,1} (vertex-vertex),
//                          EA_EB{0,1} or EA{0,1}_EB (point-on-line),
//                          or EA_EB (interior line-line).
#pragma once
#include "cuda_common.cuh"
#include <cmath>
#include <cstdint>

namespace cuda_sim {

constexpr Scalar MATH_EPSILON = 1e-12;

// Shared robustness thresholds. Kept in one place so the edge-edge classifier and
// line_line_distance_sq can never disagree about "parallel" (see fix C4).
//   PARALLEL_THRESHOLD — relative |u×v|²/(|u|²|v|²) below which two edges are parallel.
//   DEGENERATE_TRI     — relative (2·area)²/max_edge⁴ below which a triangle is a
//                        sliver with no reliable interior (fix M3).
//   TINY_LEN_SQ        — edge squared-length at/below which an edge is a point (fix M4).
constexpr Scalar PARALLEL_THRESHOLD = 1.0e-20;
constexpr Scalar DEGENERATE_TRI     = 1.0e-10;
constexpr Scalar TINY_LEN_SQ        = 1.0e-24;

__host__ __device__ __forceinline__ Scalar clamp01(Scalar t) {
    return fmin(fmax(t, (Scalar)0.0), (Scalar)1.0);
}

// Minimal 3D vector type. Float-only. Use with care: assumes Scalar=float.
struct Vec3 {
    Scalar x, y, z;

    __host__ __device__ Vec3() : x(0), y(0), z(0) {}
    __host__ __device__ Vec3(Scalar _x, Scalar _y, Scalar _z) : x(_x), y(_y), z(_z) {}
    __host__ __device__ explicit Vec3(const Scalar* ptr) : x(ptr[0]), y(ptr[1]), z(ptr[2]) {}

    __host__ __device__ __forceinline__ Vec3 operator+(const Vec3& b) const { return Vec3(x+b.x, y+b.y, z+b.z); }
    __host__ __device__ __forceinline__ Vec3 operator-(const Vec3& b) const { return Vec3(x-b.x, y-b.y, z-b.z); }
    __host__ __device__ __forceinline__ Vec3 operator*(Scalar s)      const { return Vec3(x*s, y*s, z*s); }

    __host__ __device__ __forceinline__ Scalar dot(const Vec3& b) const { return x*b.x + y*b.y + z*b.z; }
    __host__ __device__ __forceinline__ Vec3   cross(const Vec3& b) const {
        return Vec3(y*b.z - z*b.y, z*b.x - x*b.z, x*b.y - y*b.x);
    }
    __host__ __device__ __forceinline__ Scalar squaredNorm() const { return x*x + y*y + z*z; }
};

// ────────────────────────── stencil enums ──────────────────────────

enum class PointTriangleDistanceType : uint8_t {
    P_T0 = 0, P_T1 = 1, P_T2 = 2,
    P_E0 = 3, P_E1 = 4, P_E2 = 5,
    P_T  = 6,
};

enum class EdgeEdgeDistanceType : uint8_t {
    EA0_EB0 = 0, EA0_EB1 = 1,
    EA1_EB0 = 2, EA1_EB1 = 3,
    EA_EB0  = 4, EA_EB1  = 5,
    EA0_EB  = 6, EA1_EB  = 7,
    EA_EB   = 8,
};

// ──────────────────────────── d^2 primitives ────────────────────────────

__host__ __device__ __forceinline__ Scalar point_point_distance_sq(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13)
{
    Scalar dx = v01 - v11;
    Scalar dy = v02 - v12;
    Scalar dz = v03 - v13;
    return dx*dx + dy*dy + dz*dz;
}

__host__ __device__ __forceinline__ Scalar point_line_distance_sq(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar v21, Scalar v22, Scalar v23)
{
    Vec3 p0(v01, v02, v03), p1(v11, v12, v13), p2(v21, v22, v23);
    Vec3 d = p2 - p1;
    Scalar d2 = d.squaredNorm();
    if (d2 < 1e-16) return (p0 - p1).squaredNorm();
    Vec3 c = (p0 - p1).cross(d);
    return c.squaredNorm() / d2;
}

__host__ __device__ __forceinline__ Scalar point_plane_distance_sq(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar v21, Scalar v22, Scalar v23,
    Scalar v31, Scalar v32, Scalar v33)
{
    Vec3 p0(v01, v02, v03), p1(v11, v12, v13), p2(v21, v22, v23), p3(v31, v32, v33);
    Vec3 n = (p2 - p1).cross(p3 - p1);
    Scalar n2 = n.squaredNorm();
    if (n2 < 1e-16) return 0.0;
    Scalar dot_prod = (p0 - p1).dot(n);
    return (dot_prod * dot_prod) / n2;
}

__host__ __device__ __forceinline__ Scalar line_line_distance_sq(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar v21, Scalar v22, Scalar v23,
    Scalar v31, Scalar v32, Scalar v33)
{
    Vec3 p0(v01, v02, v03), p1(v11, v12, v13), p2(v21, v22, v23), p3(v31, v32, v33);
    Vec3 u = p1 - p0, w = p3 - p2;
    Vec3 n = u.cross(w);
    Scalar n2 = n.squaredNorm();
    // Parallel guard (fix C4): RELATIVE and consistent with edge_edge_distance_type.
    // Two parallel lines are separated by the perpendicular (point-to-line)
    // distance, never 0 — the old absolute `n2 < 1e-16 -> 0` reported spurious
    // contact for genuinely-separated near-parallel edges.
    if (n2 < PARALLEL_THRESHOLD * fmax((Scalar)1.0, u.squaredNorm() * w.squaredNorm())) {
        return point_line_distance_sq(v01, v02, v03, v21, v22, v23, v31, v32, v33);
    }
    Scalar dot_prod = (p2 - p0).dot(n);
    return (dot_prod * dot_prod) / n2;
}

// ─────────────────────── point-triangle dispatchers ───────────────────────

// Sliver / degenerate triangle fallback (fix M3): no reliable interior plane, so
// classify by the nearest of the three edges (clamped point-segment) and never
// return P_T. Returned edge types (P_E*) are only used with the projection
// strictly inside the segment, so their point-to-line distance equals the
// point-to-segment distance; endpoints map to the vertex types (P_T*).
__host__ __device__ __forceinline__ PointTriangleDistanceType
point_triangle_degenerate_type(const Vec3& p, const Vec3& t0, const Vec3& t1, const Vec3& t2)
{
    Scalar best = 3.402823e38f;   // FLT_MAX
    PointTriangleDistanceType best_ty = PointTriangleDistanceType::P_T0;

    Vec3 e = t1 - t0; Scalar ee = e.squaredNorm();
    Scalar t = clamp01(ee > MATH_EPSILON ? (p - t0).dot(e) / ee : (Scalar)0.0);
    Scalar d2 = (p - (t0 + e * t)).squaredNorm();
    if (d2 < best) { best = d2; best_ty = (t <= 0.0) ? PointTriangleDistanceType::P_T0
                     : ((t >= 1.0) ? PointTriangleDistanceType::P_T1 : PointTriangleDistanceType::P_E0); }

    e = t2 - t1; ee = e.squaredNorm();
    t = clamp01(ee > MATH_EPSILON ? (p - t1).dot(e) / ee : (Scalar)0.0);
    d2 = (p - (t1 + e * t)).squaredNorm();
    if (d2 < best) { best = d2; best_ty = (t <= 0.0) ? PointTriangleDistanceType::P_T1
                     : ((t >= 1.0) ? PointTriangleDistanceType::P_T2 : PointTriangleDistanceType::P_E1); }

    e = t0 - t2; ee = e.squaredNorm();
    t = clamp01(ee > MATH_EPSILON ? (p - t2).dot(e) / ee : (Scalar)0.0);
    d2 = (p - (t2 + e * t)).squaredNorm();
    if (d2 < best) { best = d2; best_ty = (t <= 0.0) ? PointTriangleDistanceType::P_T2
                     : ((t >= 1.0) ? PointTriangleDistanceType::P_T0 : PointTriangleDistanceType::P_E2); }

    return best_ty;
}

__host__ __device__ __forceinline__ PointTriangleDistanceType
point_triangle_distance_type(const Vec3& p, const Vec3& t0, const Vec3& t1, const Vec3& t2)
{
    Vec3 n = (t1 - t0).cross(t2 - t0);

    // Degenerate / sliver triangle guard (fix M3): if (2·area)² is negligible
    // relative to the edge lengths, the interior plane is unreliable and the P_T
    // branch would report a spurious 0 via point_plane_distance_sq.
    Scalar e01s = (t1 - t0).squaredNorm();
    Scalar e02s = (t2 - t0).squaredNorm();
    Scalar e12s = (t2 - t1).squaredNorm();
    Scalar maxe = fmax(e01s, fmax(e02s, e12s));
    if (n.squaredNorm() < DEGENERATE_TRI * fmax((Scalar)MATH_EPSILON, maxe * maxe)) {
        return point_triangle_degenerate_type(p, t0, t1, t2);
    }

    Vec3 e0 = t1 - t0;
    Vec3 r1_0 = e0.cross(n);
    Scalar param0_0 = e0.dot(p - t0)   / fmax(e0.squaredNorm(),   (Scalar)1e-16);
    Scalar param1_0 = r1_0.dot(p - t0) / fmax(r1_0.squaredNorm(), (Scalar)1e-16);
    if (param0_0 > 0.0 && param0_0 < 1.0 && param1_0 >= 0.0)
        return PointTriangleDistanceType::P_E0;

    Vec3 e1 = t2 - t1;
    Vec3 r1_1 = e1.cross(n);
    Scalar param0_1 = e1.dot(p - t1)   / fmax(e1.squaredNorm(),   (Scalar)1e-16);
    Scalar param1_1 = r1_1.dot(p - t1) / fmax(r1_1.squaredNorm(), (Scalar)1e-16);
    if (param0_1 > 0.0 && param0_1 < 1.0 && param1_1 >= 0.0)
        return PointTriangleDistanceType::P_E1;

    Vec3 e2 = t0 - t2;
    Vec3 r1_2 = e2.cross(n);
    Scalar param0_2 = e2.dot(p - t2)   / fmax(e2.squaredNorm(),   (Scalar)1e-16);
    Scalar param1_2 = r1_2.dot(p - t2) / fmax(r1_2.squaredNorm(), (Scalar)1e-16);
    if (param0_2 > 0.0 && param0_2 < 1.0 && param1_2 >= 0.0)
        return PointTriangleDistanceType::P_E2;

    if (param0_0 <= 0.0 && param0_2 >= 1.0) return PointTriangleDistanceType::P_T0;
    if (param0_1 <= 0.0 && param0_0 >= 1.0) return PointTriangleDistanceType::P_T1;
    if (param0_2 <= 0.0 && param0_1 >= 1.0) return PointTriangleDistanceType::P_T2;
    return PointTriangleDistanceType::P_T;
}

__host__ __device__ __forceinline__ Scalar
point_triangle_distance(const Vec3& p, const Vec3& t0, const Vec3& t1, const Vec3& t2,
                        PointTriangleDistanceType dtype)
{
    switch (dtype) {
        case PointTriangleDistanceType::P_T0: return point_point_distance_sq(p.x,p.y,p.z, t0.x,t0.y,t0.z);
        case PointTriangleDistanceType::P_T1: return point_point_distance_sq(p.x,p.y,p.z, t1.x,t1.y,t1.z);
        case PointTriangleDistanceType::P_T2: return point_point_distance_sq(p.x,p.y,p.z, t2.x,t2.y,t2.z);
        case PointTriangleDistanceType::P_E0: return point_line_distance_sq (p.x,p.y,p.z, t0.x,t0.y,t0.z, t1.x,t1.y,t1.z);
        case PointTriangleDistanceType::P_E1: return point_line_distance_sq (p.x,p.y,p.z, t1.x,t1.y,t1.z, t2.x,t2.y,t2.z);
        case PointTriangleDistanceType::P_E2: return point_line_distance_sq (p.x,p.y,p.z, t2.x,t2.y,t2.z, t0.x,t0.y,t0.z);
        case PointTriangleDistanceType::P_T:  return point_plane_distance_sq(p.x,p.y,p.z, t0.x,t0.y,t0.z, t1.x,t1.y,t1.z, t2.x,t2.y,t2.z);
        default: return 0.0;
    }
}

// The actual closest point on the triangle for a given feature type. Used by the
// signed-distance pass to get an EXACT magnitude + a direction that points at the
// closest point (not just the face plane / face normal) — see fix M6.
__host__ __device__ __forceinline__ Vec3
point_triangle_closest_point(const Vec3& p, const Vec3& t0, const Vec3& t1, const Vec3& t2,
                             PointTriangleDistanceType dtype)
{
    switch (dtype) {
        case PointTriangleDistanceType::P_T0: return t0;
        case PointTriangleDistanceType::P_T1: return t1;
        case PointTriangleDistanceType::P_T2: return t2;
        case PointTriangleDistanceType::P_E0: {
            Vec3 e = t1 - t0; Scalar ee = e.squaredNorm();
            return t0 + e * clamp01(ee > MATH_EPSILON ? (p - t0).dot(e) / ee : (Scalar)0.0);
        }
        case PointTriangleDistanceType::P_E1: {
            Vec3 e = t2 - t1; Scalar ee = e.squaredNorm();
            return t1 + e * clamp01(ee > MATH_EPSILON ? (p - t1).dot(e) / ee : (Scalar)0.0);
        }
        case PointTriangleDistanceType::P_E2: {
            Vec3 e = t0 - t2; Scalar ee = e.squaredNorm();
            return t2 + e * clamp01(ee > MATH_EPSILON ? (p - t2).dot(e) / ee : (Scalar)0.0);
        }
        case PointTriangleDistanceType::P_T: {
            Vec3 nrm = (t1 - t0).cross(t2 - t0);
            Scalar n2 = nrm.squaredNorm();
            if (n2 < MATH_EPSILON) return t0;
            return p - nrm * ((p - t0).dot(nrm) / n2);   // project p onto the plane
        }
        default: return t0;
    }
}

// ─────────────────────── edge-edge dispatchers ───────────────────────

__host__ __device__ __forceinline__ EdgeEdgeDistanceType
edge_edge_parallel_distance_type(const Vec3& ea0, const Vec3& ea1,
                                 const Vec3& eb0, const Vec3& eb1)
{
    Vec3 ea = ea1 - ea0;
    Scalar ea_sqr = fmax(ea.squaredNorm(), (Scalar)1e-16);
    Scalar alpha = (eb0 - ea0).dot(ea) / ea_sqr;
    Scalar beta  = (eb1 - ea0).dot(ea) / ea_sqr;

    uint8_t eac, ebc;
    if (alpha < 0) {
        eac = (0 <= beta && beta <= 1) ? 2 : 0;
        ebc = (beta <= alpha) ? 0 : (beta <= 1 ? 1 : 2);
    } else if (alpha > 1) {
        eac = (0 <= beta && beta <= 1) ? 2 : 1;
        ebc = (beta >= alpha) ? 0 : (0 <= beta ? 1 : 2);
    } else {
        eac = 2; ebc = 0;
    }
    return static_cast<EdgeEdgeDistanceType>(ebc < 2 ? (eac << 1 | ebc) : (6 + eac));
}

__host__ __device__ __forceinline__ EdgeEdgeDistanceType
edge_edge_distance_type(const Vec3& ea0, const Vec3& ea1,
                        const Vec3& eb0, const Vec3& eb1)
{
    Vec3 u = ea1 - ea0;
    Vec3 v = eb1 - eb0;
    Vec3 w = ea0 - eb0;

    Scalar a = u.squaredNorm();
    Scalar b = u.dot(v);
    Scalar c = v.squaredNorm();
    Scalar d = u.dot(w);
    Scalar e = v.dot(w);
    Scalar D = a * c - b * b;

    // Zero-length (point) edges: project the point onto the OTHER segment and
    // clamp to its endpoints, so we never measure to the infinite line (fix M4).
    if (a <= TINY_LEN_SQ && c <= TINY_LEN_SQ) return EdgeEdgeDistanceType::EA0_EB0;
    if (a <= TINY_LEN_SQ) {                    // ea is a point: classify vs segment eb
        Scalar tb = e / c;                     // param of ea0 projected onto eb
        return tb <= 0.0 ? EdgeEdgeDistanceType::EA0_EB0
             : (tb >= 1.0 ? EdgeEdgeDistanceType::EA0_EB1 : EdgeEdgeDistanceType::EA0_EB);
    }
    if (c <= TINY_LEN_SQ) {                    // eb is a point: classify vs segment ea
        Scalar ta = -d / a;                    // param of eb0 projected onto ea
        return ta <= 0.0 ? EdgeEdgeDistanceType::EA0_EB0
             : (ta >= 1.0 ? EdgeEdgeDistanceType::EA1_EB0 : EdgeEdgeDistanceType::EA_EB0);
    }

    Scalar parallel_tolerance = PARALLEL_THRESHOLD * fmax((Scalar)1.0, a * c);
    if (u.cross(v).squaredNorm() < parallel_tolerance) {
        return edge_edge_parallel_distance_type(ea0, ea1, eb0, eb1);
    }

    EdgeEdgeDistanceType default_case = EdgeEdgeDistanceType::EA_EB;
    Scalar sN = (b * e - c * d);
    Scalar tN, tD;

    if (sN <= 0.0) {
        tN = e; tD = c;
        default_case = EdgeEdgeDistanceType::EA0_EB;
    } else if (sN >= D) {
        tN = e + b; tD = c;
        default_case = EdgeEdgeDistanceType::EA1_EB;
    } else {
        tN = (a * e - b * d);
        tD = D;
        if (tN > 0.0 && tN < tD && u.cross(v).squaredNorm() < parallel_tolerance) {
            if (sN < D / 2.0) { tN = e;     tD = c; default_case = EdgeEdgeDistanceType::EA0_EB; }
            else              { tN = e + b; tD = c; default_case = EdgeEdgeDistanceType::EA1_EB; }
        }
    }

    if (tN <= 0.0) {
        if (-d <= 0.0)      return EdgeEdgeDistanceType::EA0_EB0;
        else if (-d >= a)   return EdgeEdgeDistanceType::EA1_EB0;
        else                return EdgeEdgeDistanceType::EA_EB0;
    } else if (tN >= tD) {
        if ((-d + b) <= 0.0)    return EdgeEdgeDistanceType::EA0_EB1;
        else if ((-d + b) >= a) return EdgeEdgeDistanceType::EA1_EB1;
        else                    return EdgeEdgeDistanceType::EA_EB1;
    }
    return default_case;
}

__host__ __device__ __forceinline__ Scalar
edge_edge_distance(const Vec3& ea0, const Vec3& ea1, const Vec3& eb0, const Vec3& eb1,
                   EdgeEdgeDistanceType dtype)
{
    switch (dtype) {
        case EdgeEdgeDistanceType::EA0_EB0: return point_point_distance_sq(ea0.x,ea0.y,ea0.z, eb0.x,eb0.y,eb0.z);
        case EdgeEdgeDistanceType::EA0_EB1: return point_point_distance_sq(ea0.x,ea0.y,ea0.z, eb1.x,eb1.y,eb1.z);
        case EdgeEdgeDistanceType::EA1_EB0: return point_point_distance_sq(ea1.x,ea1.y,ea1.z, eb0.x,eb0.y,eb0.z);
        case EdgeEdgeDistanceType::EA1_EB1: return point_point_distance_sq(ea1.x,ea1.y,ea1.z, eb1.x,eb1.y,eb1.z);
        case EdgeEdgeDistanceType::EA_EB0:  return point_line_distance_sq (eb0.x,eb0.y,eb0.z, ea0.x,ea0.y,ea0.z, ea1.x,ea1.y,ea1.z);
        case EdgeEdgeDistanceType::EA_EB1:  return point_line_distance_sq (eb1.x,eb1.y,eb1.z, ea0.x,ea0.y,ea0.z, ea1.x,ea1.y,ea1.z);
        case EdgeEdgeDistanceType::EA0_EB:  return point_line_distance_sq (ea0.x,ea0.y,ea0.z, eb0.x,eb0.y,eb0.z, eb1.x,eb1.y,eb1.z);
        case EdgeEdgeDistanceType::EA1_EB:  return point_line_distance_sq (ea1.x,ea1.y,ea1.z, eb0.x,eb0.y,eb0.z, eb1.x,eb1.y,eb1.z);
        case EdgeEdgeDistanceType::EA_EB:   return line_line_distance_sq  (ea0.x,ea0.y,ea0.z, ea1.x,ea1.y,ea1.z, eb0.x,eb0.y,eb0.z, eb1.x,eb1.y,eb1.z);
        default: return 0.0;
    }
}

}  // namespace cuda_sim
