// Distance + gradient primitives for IPC contact stencils.
// Self-contained: depends only on cuda_common.cuh.
//
// Returns SQUARED Euclidean distances (d^2). Two stencil families:
//   * Point-Triangle (PT): closest feature is one of T0/T1/T2 (vertex),
//                          E0/E1/E2 (edge), or T (triangle interior).
//   * Edge-Edge   (EE):    closest feature is one of EA{0,1}_EB{0,1} (vertex-vertex),
//                          EA_EB{0,1} or EA{0,1}_EB (point-on-line),
//                          or EA_EB (interior line-line).
//
// Each gradient returns d(d^2)/dx for the involved-vertex stencil packed as
//   PT: 12 floats over (p, t0, t1, t2)
//   EE: 12 floats over (ea0, ea1, eb0, eb1)
#pragma once
#include "cuda_common.cuh"
#include <cmath>
#include <cstdint>

namespace cuda_sim {

constexpr Scalar MATH_EPSILON = 1e-12;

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
    Vec3 n = (p1 - p0).cross(p3 - p2);
    Scalar n2 = n.squaredNorm();
    if (n2 < 1e-16) return 0.0;
    Scalar dot_prod = (p2 - p0).dot(n);
    return (dot_prod * dot_prod) / n2;
}

// ──────────────────────────── d^2 gradients ────────────────────────────

// All gradients return d(d^2)/dx for the involved vertices, packed sequentially.
//   point_point_distance_gradient  → 6  floats: (p, q)
//   point_line_distance_gradient   → 9  floats: (p, a, b)
//   point_plane_distance_gradient  → 12 floats: (p, t0, t1, t2)
//   line_line_distance_gradient    → 12 floats: (a0, a1, b0, b1)

__host__ __device__ __forceinline__ void point_point_distance_gradient(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar g[6])
{
    Scalar dx = v01 - v11, dy = v02 - v12, dz = v03 - v13;
    g[0] =  2.0 * dx; g[1] =  2.0 * dy; g[2] =  2.0 * dz;
    g[3] = -2.0 * dx; g[4] = -2.0 * dy; g[5] = -2.0 * dz;
}

__host__ __device__ __forceinline__ void point_line_distance_gradient(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar v21, Scalar v22, Scalar v23,
    Scalar g[9])
{
    Scalar t17, t18, t19, t20, t21, t22, t23, t24, t25, t42, t44, t45, t46, t43, t50, t51, t52;

    t17 = -v11 + v01; t18 = -v12 + v02; t19 = -v13 + v03;
    t20 = -v21 + v01; t21 = -v22 + v02; t22 = -v23 + v03;
    t23 = -v21 + v11; t24 = -v22 + v12; t25 = -v23 + v13;
    t42 = 1.0 / ((t23 * t23 + t24 * t24) + t25 * t25);
    t44 = t17 * t21 + -(t18 * t20);
    t45 = t17 * t22 + -(t19 * t20);
    t46 = t18 * t22 + -(t19 * t21);
    t43 = t42 * t42;
    t50 = (t44 * t44 + t45 * t45) + t46 * t46;
    t51 = (v11 * 2.0 + -(v21 * 2.0)) * t43 * t50;
    t52 = (v12 * 2.0 + -(v22 * 2.0)) * t43 * t50;
    t43 = (v13 * 2.0 + -(v23 * 2.0)) * t43 * t50;
    g[0] =  t42 * (t24 * t44 * 2.0 + t25 * t45 * 2.0);
    g[1] = -t42 * (t23 * t44 * 2.0 - t25 * t46 * 2.0);
    g[2] = -t42 * (t23 * t45 * 2.0 + t24 * t46 * 2.0);
    g[3] = -t51 - t42 * (t21 * t44 * 2.0 + t22 * t45 * 2.0);
    g[4] = -t52 + t42 * (t20 * t44 * 2.0 - t22 * t46 * 2.0);
    g[5] = -t43 + t42 * (t20 * t45 * 2.0 + t21 * t46 * 2.0);
    g[6] =  t51 + t42 * (t18 * t44 * 2.0 + t19 * t45 * 2.0);
    g[7] =  t52 - t42 * (t17 * t44 * 2.0 - t19 * t46 * 2.0);
    g[8] =  t43 - t42 * (t17 * t45 * 2.0 + t18 * t46 * 2.0);
}

__host__ __device__ __forceinline__ void point_plane_distance_gradient(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar v21, Scalar v22, Scalar v23,
    Scalar v31, Scalar v32, Scalar v33,
    Scalar g[12])
{
    Scalar t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22,
           t32, t33, t34, t43, t45, t44, t46;

    t11 = -v11 + v01; t12 = -v12 + v02; t13 = -v13 + v03;
    t14 = -v21 + v11; t15 = -v22 + v12; t16 = -v23 + v13;
    t17 = -v31 + v11; t18 = -v32 + v12; t19 = -v33 + v13;
    t20 = -v31 + v21; t21 = -v32 + v22; t22 = -v33 + v23;
    t32 = t14 * t18 + -(t15 * t17);
    t33 = t14 * t19 + -(t16 * t17);
    t34 = t15 * t19 + -(t16 * t18);
    t43 = 1.0 / ((t32 * t32 + t33 * t33) + t34 * t34);
    t45 = (t13 * t32 + t11 * t34) + -(t12 * t33);
    t44 = t43 * t43;
    t46 = t45 * t45;
    g[0] =  t34 * t43 * t45 *  2.0;
    g[1] =  t33 * t43 * t45 * -2.0;
    g[2] =  t32 * t43 * t45 *  2.0;
    t45 *= t43;
    g[3]  = -t44 * t46 * (t21 * t32 * 2.0 + t22 * t33 * 2.0)
          - t45 * ((t34 + t12 * t22) - t13 * t21) * 2.0;
    t43 = t44 * t46;
    g[4]  =  t43 * (t20 * t32 * 2.0 - t22 * t34 * 2.0)
          +  t45 * ((t33 + t11 * t22) - t13 * t20) * 2.0;
    g[5]  =  t43 * (t20 * t33 * 2.0 + t21 * t34 * 2.0)
          -  t45 * ((t32 + t11 * t21) - t12 * t20) * 2.0;
    g[6]  =  t45 * (t12 * t19 - t13 * t18) *  2.0
          +  t43 * (t18 * t32 * 2.0 + t19 * t33 * 2.0);
    g[7]  =  t45 * (t11 * t19 - t13 * t17) * -2.0
          -  t43 * (t17 * t32 * 2.0 - t19 * t34 * 2.0);
    g[8]  =  t45 * (t11 * t18 - t12 * t17) *  2.0
          -  t43 * (t17 * t33 * 2.0 + t18 * t34 * 2.0);
    g[9]  =  t45 * (t12 * t16 - t13 * t15) * -2.0
          -  t43 * (t15 * t32 * 2.0 + t16 * t33 * 2.0);
    g[10] =  t45 * (t11 * t16 - t13 * t14) *  2.0
          +  t43 * (t14 * t32 * 2.0 - t16 * t34 * 2.0);
    g[11] =  t45 * (t11 * t15 - t12 * t14) * -2.0
          +  t43 * (t14 * t33 * 2.0 + t15 * t34 * 2.0);
}

__host__ __device__ __forceinline__ void line_line_distance_gradient(
    Scalar v01, Scalar v02, Scalar v03,
    Scalar v11, Scalar v12, Scalar v13,
    Scalar v21, Scalar v22, Scalar v23,
    Scalar v31, Scalar v32, Scalar v33,
    Scalar g[12])
{
    Scalar t11, t12, t13, t14, t15, t16, t17, t18, t19,
           t32, t33, t34, t35, t36, t37, t44, t45, t46,
           t75, t77, t76, t78, t79, t80, t81, t83;

    t11 = -v11 + v01; t12 = -v12 + v02; t13 = -v13 + v03;
    t14 = -v21 + v01; t15 = -v22 + v02; t16 = -v23 + v03;
    t17 = -v31 + v21; t18 = -v32 + v22; t19 = -v33 + v23;
    t32 = t14 * t18; t33 = t15 * t17;
    t34 = t14 * t19; t35 = t16 * t17;
    t36 = t15 * t19; t37 = t16 * t18;
    t44 = t11 * t18 + -(t12 * t17);
    t45 = t11 * t19 + -(t13 * t17);
    t46 = t12 * t19 + -(t13 * t18);
    t75 = 1.0 / ((t44 * t44 + t45 * t45) + t46 * t46);
    t77 = (t16 * t44 + t14 * t46) + -(t15 * t45);
    t76 = t75 * t75;
    t78 = t77 * t77;
    t79 = (t12 * t44 * 2.0 + t13 * t45 * 2.0) * t76 * t78;
    t80 = (t11 * t45 * 2.0 + t12 * t46 * 2.0) * t76 * t78;
    t81 = (t18 * t44 * 2.0 + t19 * t45 * 2.0) * t76 * t78;
    t18 = (t17 * t45 * 2.0 + t18 * t46 * 2.0) * t76 * t78;
    t83 = (t11 * t44 * 2.0 + -(t13 * t46 * 2.0)) * t76 * t78;
    t19 = (t17 * t44 * 2.0 + -(t19 * t46 * 2.0)) * t76 * t78;
    t76 = t75 * t77;
    g[0] = -t81 + t76 * ((-t36 + t37) + t46) * 2.0;
    g[1] =  t19 - t76 * ((-t34 + t35) + t45) * 2.0;
    g[2] =  t18 + t76 * ((-t32 + t33) + t44) * 2.0;
    g[3] =  t81 + t76 * (t36 - t37) * 2.0;
    g[4] = -t19 - t76 * (t34 - t35) * 2.0;
    g[5] = -t18 + t76 * (t32 - t33) * 2.0;
    t17 = t12 * t16 + -(t13 * t15);
    g[6] =  t79 - t76 * (t17 + t46) * 2.0;
    t18 = t11 * t16 + -(t13 * t14);
    g[7] = -t83 + t76 * (t18 + t45) * 2.0;
    t19 = t11 * t15 + -(t12 * t14);
    g[8] = -t80 - t76 * (t19 + t44) * 2.0;
    g[9]  = -t79 + t76 * t17 * 2.0;
    g[10] =  t83 - t76 * t18 * 2.0;
    g[11] =  t80 + t76 * t19 * 2.0;
}

// Scatter ``local_g`` (3 * num_blocks values) into the 12-element ``global_g``
// according to ``map[i]`` ∈ {0..3}, zero-filling unused slots.
__host__ __device__ __forceinline__ void assemble_gradient(
    const Scalar* local_g, Scalar* global_g, const int* map, int num_blocks)
{
    #pragma unroll
    for (int i = 0; i < 12; ++i) global_g[i] = 0.0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= num_blocks) break;
        int b = map[i];
        global_g[b * 3 + 0] = local_g[i * 3 + 0];
        global_g[b * 3 + 1] = local_g[i * 3 + 1];
        global_g[b * 3 + 2] = local_g[i * 3 + 2];
    }
}

// ─────────────────────── point-triangle dispatchers ───────────────────────

__host__ __device__ __forceinline__ PointTriangleDistanceType
point_triangle_distance_type(const Vec3& p, const Vec3& t0, const Vec3& t1, const Vec3& t2)
{
    Vec3 n = (t1 - t0).cross(t2 - t0);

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

__host__ __device__ __forceinline__ void
point_triangle_distance_gradient(const Vec3& p, const Vec3& t0, const Vec3& t1, const Vec3& t2,
                                 PointTriangleDistanceType dtype, Scalar* g)
{
    Scalar local_g[12];
    int map[4];

    switch (dtype) {
        case PointTriangleDistanceType::P_T0:
            point_point_distance_gradient(p.x,p.y,p.z, t0.x,t0.y,t0.z, local_g);
            map[0] = 0; map[1] = 1; assemble_gradient(local_g, g, map, 2); break;
        case PointTriangleDistanceType::P_T1:
            point_point_distance_gradient(p.x,p.y,p.z, t1.x,t1.y,t1.z, local_g);
            map[0] = 0; map[1] = 2; assemble_gradient(local_g, g, map, 2); break;
        case PointTriangleDistanceType::P_T2:
            point_point_distance_gradient(p.x,p.y,p.z, t2.x,t2.y,t2.z, local_g);
            map[0] = 0; map[1] = 3; assemble_gradient(local_g, g, map, 2); break;
        case PointTriangleDistanceType::P_E0:
            point_line_distance_gradient(p.x,p.y,p.z, t0.x,t0.y,t0.z, t1.x,t1.y,t1.z, local_g);
            map[0] = 0; map[1] = 1; map[2] = 2; assemble_gradient(local_g, g, map, 3); break;
        case PointTriangleDistanceType::P_E1:
            point_line_distance_gradient(p.x,p.y,p.z, t1.x,t1.y,t1.z, t2.x,t2.y,t2.z, local_g);
            map[0] = 0; map[1] = 2; map[2] = 3; assemble_gradient(local_g, g, map, 3); break;
        case PointTriangleDistanceType::P_E2:
            point_line_distance_gradient(p.x,p.y,p.z, t2.x,t2.y,t2.z, t0.x,t0.y,t0.z, local_g);
            map[0] = 0; map[1] = 3; map[2] = 1; assemble_gradient(local_g, g, map, 3); break;
        case PointTriangleDistanceType::P_T:
            point_plane_distance_gradient(p.x,p.y,p.z, t0.x,t0.y,t0.z, t1.x,t1.y,t1.z, t2.x,t2.y,t2.z, g);
            break;
        default: break;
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
    constexpr Scalar PARALLEL_THRESHOLD = 1.0e-20;

    Vec3 u = ea1 - ea0;
    Vec3 v = eb1 - eb0;
    Vec3 w = ea0 - eb0;

    Scalar a = u.squaredNorm();
    Scalar b = u.dot(v);
    Scalar c = v.squaredNorm();
    Scalar d = u.dot(w);
    Scalar e = v.dot(w);
    Scalar D = a * c - b * b;

    if (a == 0.0 && c == 0.0) return EdgeEdgeDistanceType::EA0_EB0;
    if (a == 0.0)             return EdgeEdgeDistanceType::EA0_EB;
    if (c == 0.0)             return EdgeEdgeDistanceType::EA_EB0;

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

__host__ __device__ __forceinline__ void
edge_edge_distance_gradient(const Vec3& ea0, const Vec3& ea1, const Vec3& eb0, const Vec3& eb1,
                            EdgeEdgeDistanceType dtype, Scalar* g)
{
    Scalar local_g[12];
    int map[4];

    switch (dtype) {
        case EdgeEdgeDistanceType::EA0_EB0:
            point_point_distance_gradient(ea0.x,ea0.y,ea0.z, eb0.x,eb0.y,eb0.z, local_g);
            map[0] = 0; map[1] = 2; assemble_gradient(local_g, g, map, 2); break;
        case EdgeEdgeDistanceType::EA0_EB1:
            point_point_distance_gradient(ea0.x,ea0.y,ea0.z, eb1.x,eb1.y,eb1.z, local_g);
            map[0] = 0; map[1] = 3; assemble_gradient(local_g, g, map, 2); break;
        case EdgeEdgeDistanceType::EA1_EB0:
            point_point_distance_gradient(ea1.x,ea1.y,ea1.z, eb0.x,eb0.y,eb0.z, local_g);
            map[0] = 1; map[1] = 2; assemble_gradient(local_g, g, map, 2); break;
        case EdgeEdgeDistanceType::EA1_EB1:
            point_point_distance_gradient(ea1.x,ea1.y,ea1.z, eb1.x,eb1.y,eb1.z, local_g);
            map[0] = 1; map[1] = 3; assemble_gradient(local_g, g, map, 2); break;
        case EdgeEdgeDistanceType::EA_EB0:
            point_line_distance_gradient(eb0.x,eb0.y,eb0.z, ea0.x,ea0.y,ea0.z, ea1.x,ea1.y,ea1.z, local_g);
            map[0] = 2; map[1] = 0; map[2] = 1; assemble_gradient(local_g, g, map, 3); break;
        case EdgeEdgeDistanceType::EA_EB1:
            point_line_distance_gradient(eb1.x,eb1.y,eb1.z, ea0.x,ea0.y,ea0.z, ea1.x,ea1.y,ea1.z, local_g);
            map[0] = 3; map[1] = 0; map[2] = 1; assemble_gradient(local_g, g, map, 3); break;
        case EdgeEdgeDistanceType::EA0_EB:
            point_line_distance_gradient(ea0.x,ea0.y,ea0.z, eb0.x,eb0.y,eb0.z, eb1.x,eb1.y,eb1.z, local_g);
            map[0] = 0; map[1] = 2; map[2] = 3; assemble_gradient(local_g, g, map, 3); break;
        case EdgeEdgeDistanceType::EA1_EB:
            point_line_distance_gradient(ea1.x,ea1.y,ea1.z, eb0.x,eb0.y,eb0.z, eb1.x,eb1.y,eb1.z, local_g);
            map[0] = 1; map[1] = 2; map[2] = 3; assemble_gradient(local_g, g, map, 3); break;
        case EdgeEdgeDistanceType::EA_EB:
            line_line_distance_gradient(ea0.x,ea0.y,ea0.z, ea1.x,ea1.y,ea1.z, eb0.x,eb0.y,eb0.z, eb1.x,eb1.y,eb1.z, g);
            break;
        default: break;
    }
}

}  // namespace cuda_sim
