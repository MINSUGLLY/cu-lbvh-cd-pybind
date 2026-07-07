#include <torch/extension.h>
#include "bvh.cuh"

namespace py = pybind11;

namespace cuda_sim {
torch::Tensor query_candidate_pairs(
    const BVH& bvh, torch::Tensor query_pos, float d_hat, int max_pairs);

torch::Tensor query_edge_edge_pairs(
    const BVH& bvh, torch::Tensor query_edge_pos, float d_hat, int max_pairs);

torch::Tensor compute_ipc_force(
    torch::Tensor garment_pos,
    torch::Tensor collider_pos,
    torch::Tensor collider_faces,
    torch::Tensor pairs,
    float kappa,
    float d_hat);

torch::Tensor compute_ipc_ee_force(
    torch::Tensor garment_pos,
    torch::Tensor garment_edges,
    torch::Tensor collider_pos,
    torch::Tensor collider_edges,
    torch::Tensor pairs,
    float kappa,
    float d_hat);

torch::Tensor compute_ipc_pt_force_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_faces,
    torch::Tensor pairs,
    float kappa,
    float d_hat);

torch::Tensor compute_ipc_ee_force_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_edges,
    torch::Tensor pairs,
    float kappa,
    float d_hat);

torch::Tensor compute_pt_dmin(
    torch::Tensor garment_pos,
    torch::Tensor collider_pos,
    torch::Tensor collider_faces,
    torch::Tensor pairs,
    int num_garment_verts,
    float r_init);

torch::Tensor compute_ee_dmin(
    torch::Tensor garment_pos,
    torch::Tensor garment_edges,
    torch::Tensor collider_pos,
    torch::Tensor collider_edges,
    torch::Tensor pairs,
    int num_garment_edges,
    float r_init);

torch::Tensor compute_pt_dmin_face_side(
    torch::Tensor collider_pos,
    torch::Tensor cloth_pos,
    torch::Tensor cloth_faces,
    torch::Tensor pairs,
    int num_cloth_faces,
    float r_init);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_pt_signed_distance(
    torch::Tensor garment_pos,
    torch::Tensor collider_pos,
    torch::Tensor collider_faces,
    torch::Tensor pairs,
    int num_garment_verts);

std::tuple<torch::Tensor, torch::Tensor> compute_pt_dmin_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_faces,
    torch::Tensor pairs,
    int num_cloth_verts,
    int num_cloth_faces,
    float r_init);

torch::Tensor compute_ee_dmin_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_edges,
    torch::Tensor pairs,
    int num_cloth_edges,
    float r_init);
}

namespace {

// Lightweight wrapper exposing the C++ BVH via PyTorch tensors.
class BVHWrapper {
public:
    BVHWrapper() = default;

    void init(int max_primitives) {
        TORCH_CHECK(max_primitives > 0, "max_primitives must be > 0");
        max_primitives_ = max_primitives;
        bvh_.init(max_primitives);
        initialized_ = true;
    }

    void build(torch::Tensor pos, torch::Tensor faces) {
        TORCH_CHECK(initialized_, "BVH.init(max_primitives) must be called before build()");
        TORCH_CHECK(pos.is_cuda() && faces.is_cuda(), "pos and faces must be CUDA tensors");
        TORCH_CHECK(pos.scalar_type() == torch::kFloat32, "pos must be float32");
        TORCH_CHECK(faces.scalar_type() == torch::kInt32, "faces must be int32");
        TORCH_CHECK(pos.is_contiguous() && faces.is_contiguous(), "pos and faces must be contiguous");
        TORCH_CHECK(pos.dim() == 2 && pos.size(1) == 3, "pos must be [V, 3]");
        TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3, "faces must be [F, 3]");

        int num_verts = static_cast<int>(pos.size(0));
        int num_faces = static_cast<int>(faces.size(0));
        TORCH_CHECK(num_faces <= max_primitives_,
                    "num_faces=", num_faces, " exceeds max_primitives=", max_primitives_);

        // Static collider: pos_pred == pos.
        bvh_.build(pos.data_ptr<cuda_sim::Scalar>(),
                   pos.data_ptr<cuda_sim::Scalar>(),
                   num_verts,
                   faces.data_ptr<int>(),
                   num_faces);
    }

    // Returns scene AABB as a CPU float tensor [6]: (min_x, min_y, min_z, max_x, max_y, max_z).
    torch::Tensor scene_aabb() const {
        TORCH_CHECK(initialized_, "BVH not initialized");
        cuda_sim::AABBf box = bvh_.getSceneAABB();
        auto out = torch::empty({6}, torch::dtype(torch::kFloat32).device(torch::kCPU));
        auto* p = out.data_ptr<float>();
        p[0] = box.min_x; p[1] = box.min_y; p[2] = box.min_z;
        p[3] = box.max_x; p[4] = box.max_y; p[5] = box.max_z;
        return out;
    }

    int max_stack_size() const { return bvh_.getMaxStackSize(); }
    int num_faces() const { return bvh_.getNumFaces(); }

    torch::Tensor query_candidate_pairs(torch::Tensor query_pos, float d_hat, int max_pairs) {
        TORCH_CHECK(initialized_, "BVH not initialized");
        return cuda_sim::query_candidate_pairs(bvh_, query_pos, d_hat, max_pairs);
    }

    torch::Tensor query_edge_edge_pairs(torch::Tensor query_edge_pos, float d_hat, int max_pairs) {
        TORCH_CHECK(initialized_, "BVH not initialized");
        return cuda_sim::query_edge_edge_pairs(bvh_, query_edge_pos, d_hat, max_pairs);
    }

    cuda_sim::BVH& raw() { return bvh_; }

private:
    cuda_sim::BVH bvh_;
    int max_primitives_ = 0;
    bool initialized_ = false;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "cucollide CUDA extension (LBVH broadphase + IPC barrier forces).";

    py::class_<BVHWrapper>(m, "BVH")
        .def(py::init<>())
        .def("init", &BVHWrapper::init,
             "Allocate BVH for up to ``max_primitives`` faces.",
             py::arg("max_primitives"))
        .def("build", &BVHWrapper::build,
             "Build BVH from current vertex positions [V, 3] (float32 cuda) "
             "and face indices [F, 3] (int32 cuda).",
             py::arg("pos"), py::arg("faces"))
        .def("scene_aabb", &BVHWrapper::scene_aabb,
             "Return scene AABB [6] = (min_xyz, max_xyz) as float32 CPU tensor.")
        .def("max_stack_size", &BVHWrapper::max_stack_size,
             "BVH max traversal depth observed on last build (>=1).")
        .def("num_faces", &BVHWrapper::num_faces,
             "Number of faces from the last build.")
        .def("query_candidate_pairs", &BVHWrapper::query_candidate_pairs,
             "Per-vertex broadphase: returns [M, 2] int32 cuda tensor of "
             "(vertex_idx, face_idx) candidate pairs whose face AABB inflated by "
             "d_hat overlaps the vertex. Throws if produced count > max_pairs.",
             py::arg("query_pos"), py::arg("d_hat"), py::arg("max_pairs"))
        .def("query_edge_edge_pairs", &BVHWrapper::query_edge_edge_pairs,
             "Per-edge broadphase: each query edge is given as 2 endpoint "
             "positions [N, 2, 3]; the BVH leaves are interpreted as collider "
             "edges. Returns [M, 2] int32 cuda tensor of (q_edge_idx, c_edge_idx) "
             "candidate pairs whose AABB-vs-AABB intersection (with d_hat margin) "
             "is non-empty.",
             py::arg("query_edge_pos"), py::arg("d_hat"), py::arg("max_pairs"));

    m.def("compute_ipc_force", &cuda_sim::compute_ipc_force,
          "Per-vertex IPC barrier force on the garment from a list of "
          "(vertex_id, face_id) candidate pairs. Returns force [N, 3] float32 cuda. "
          "Active region: d^2 < d_hat^2.",
          py::arg("garment_pos"), py::arg("collider_pos"), py::arg("collider_faces"),
          py::arg("pairs"), py::arg("kappa"), py::arg("d_hat"));

    m.def("compute_ipc_ee_force", &cuda_sim::compute_ipc_ee_force,
          "Per-vertex IPC barrier force on the garment from a list of edge-edge "
          "candidate pairs (g_edge_id, c_edge_id). Force is scattered onto the "
          "two endpoints of each garment edge; collider endpoints are kinematic. "
          "Returns force [N_g, 3] float32 cuda.",
          py::arg("garment_pos"), py::arg("garment_edges"),
          py::arg("collider_pos"), py::arg("collider_edges"),
          py::arg("pairs"), py::arg("kappa"), py::arg("d_hat"));

    m.def("compute_ipc_pt_force_self", &cuda_sim::compute_ipc_pt_force_self,
          "Self-collision PT force: cloth-vs-cloth point-triangle. Each pair "
          "(vertex, face) contributes force to all 4 stencil endpoints "
          "(vertex + face's 3 vertices). Caller is responsible for adjacency "
          "filtering (vertex ∈ face).",
          py::arg("cloth_pos"), py::arg("cloth_faces"),
          py::arg("pairs"), py::arg("kappa"), py::arg("d_hat"));

    m.def("compute_ipc_ee_force_self", &cuda_sim::compute_ipc_ee_force_self,
          "Self-collision EE force: cloth-vs-cloth edge-edge. Each pair "
          "(edge_a, edge_b) contributes force to all 4 stencil endpoints "
          "(2 endpoints per edge). Caller is responsible for adjacency "
          "filtering (no shared vertex) and duplicate-pair dedup (a < b).",
          py::arg("cloth_pos"), py::arg("cloth_edges"),
          py::arg("pairs"), py::arg("kappa"), py::arg("d_hat"));

    m.def("compute_pt_dmin", &cuda_sim::compute_pt_dmin,
          "OGC trust-region helper: per cloth vertex, atomicMin of exact PT "
          "distance over all (cloth_v, collider_f) candidate pairs. "
          "Returns dmin_v_g [N_g] float32 cuda; primitives with no candidate "
          "pair retain the sentinel value ``r_init``.",
          py::arg("garment_pos"), py::arg("collider_pos"),
          py::arg("collider_faces"), py::arg("pairs"),
          py::arg("num_garment_verts"), py::arg("r_init"));

    m.def("compute_ee_dmin", &cuda_sim::compute_ee_dmin,
          "OGC trust-region helper: per cloth edge, atomicMin of exact EE "
          "distance over all (cloth_e, collider_e) candidate pairs. "
          "Returns dmin_eg [E_g] float32 cuda.",
          py::arg("garment_pos"), py::arg("garment_edges"),
          py::arg("collider_pos"), py::arg("collider_edges"),
          py::arg("pairs"), py::arg("num_garment_edges"), py::arg("r_init"));

    m.def("compute_pt_dmin_face_side", &cuda_sim::compute_pt_dmin_face_side,
          "OGC trust-region helper (face-side): per cloth face, atomicMin of "
          "exact PT distance from collider vertices to that cloth face. Pairs "
          "come from a broadphase that queries collider verts against the "
          "cloth-face BVH. Returns dmin_t [F_g] float32 cuda.",
          py::arg("collider_pos"), py::arg("cloth_pos"), py::arg("cloth_faces"),
          py::arg("pairs"), py::arg("num_cloth_faces"), py::arg("r_init"));

    m.def("compute_pt_signed_distance", &cuda_sim::compute_pt_signed_distance,
          "Per-cloth-vertex closest-face PT signed distance + outward CCW normal "
          "for active penetration recovery. Two-pass: pair-side atomicMin packs "
          "(d², face_id) into uint64 to find the closest face; per-vertex pass "
          "recovers signed distance (positive outside, negative inside) and "
          "unit outward normal. Vertices with no candidate within the broadphase "
          "search radius receive (sd=+inf, normal=(0,0,0), face_id=-1). "
          "Returns (signed_dist [N_g], normal [N_g, 3], best_face_id [N_g]).",
          py::arg("garment_pos"), py::arg("collider_pos"),
          py::arg("collider_faces"), py::arg("pairs"),
          py::arg("num_garment_verts"));

    m.def("compute_pt_dmin_self", &cuda_sim::compute_pt_dmin_self,
          "OGC trust-region helper (self-collision): per cloth vertex AND per "
          "cloth face, atomicMin of exact PT distance over all (cloth_v, "
          "cloth_f) candidate pairs. Caller already filtered (v ∈ face). "
          "Returns (dmin_v [N], dmin_t [F]) float32 cuda.",
          py::arg("cloth_pos"), py::arg("cloth_faces"), py::arg("pairs"),
          py::arg("num_cloth_verts"), py::arg("num_cloth_faces"),
          py::arg("r_init"));

    m.def("compute_ee_dmin_self", &cuda_sim::compute_ee_dmin_self,
          "OGC trust-region helper (self-collision): per cloth edge, atomicMin "
          "of exact EE distance over all (edge_a, edge_b) candidate pairs. "
          "Updates BOTH a and b sides. Caller already filtered (no shared "
          "vertex) and deduped (a < b). Returns dmin_e [E] float32 cuda.",
          py::arg("cloth_pos"), py::arg("cloth_edges"), py::arg("pairs"),
          py::arg("num_cloth_edges"), py::arg("r_init"));
}
