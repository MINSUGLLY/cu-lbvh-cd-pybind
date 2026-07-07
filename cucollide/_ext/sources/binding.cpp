#include <torch/extension.h>
#include "bvh.cuh"

namespace py = pybind11;

namespace cuda_sim {
torch::Tensor query_candidate_pairs(
    const BVH& bvh, torch::Tensor query_pos, float radius, int max_pairs);

torch::Tensor query_edge_edge_pairs(
    const BVH& bvh, torch::Tensor query_edge_pos, float radius, int max_pairs);

torch::Tensor compute_pt_dmin(
    torch::Tensor query_pos,
    torch::Tensor mesh_pos,
    torch::Tensor mesh_faces,
    torch::Tensor pairs,
    int num_query_verts,
    float r_init);

torch::Tensor compute_ee_dmin(
    torch::Tensor query_pos,
    torch::Tensor query_edges,
    torch::Tensor mesh_pos,
    torch::Tensor mesh_edges,
    torch::Tensor pairs,
    int num_query_edges,
    float r_init);

torch::Tensor compute_pt_dmin_face_side(
    torch::Tensor mesh_pos,
    torch::Tensor query_pos,
    torch::Tensor query_faces,
    torch::Tensor pairs,
    int num_query_faces,
    float r_init);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_pt_signed_distance(
    torch::Tensor query_pos,
    torch::Tensor mesh_pos,
    torch::Tensor mesh_faces,
    torch::Tensor pairs,
    int num_query_verts);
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

        // Static mesh: pos_pred == pos.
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

    torch::Tensor query_candidate_pairs(torch::Tensor query_pos, float radius, int max_pairs) {
        TORCH_CHECK(initialized_, "BVH not initialized");
        return cuda_sim::query_candidate_pairs(bvh_, query_pos, radius, max_pairs);
    }

    torch::Tensor query_edge_edge_pairs(torch::Tensor query_edge_pos, float radius, int max_pairs) {
        TORCH_CHECK(initialized_, "BVH not initialized");
        return cuda_sim::query_edge_edge_pairs(bvh_, query_edge_pos, radius, max_pairs);
    }

    cuda_sim::BVH& raw() { return bvh_; }

private:
    cuda_sim::BVH bvh_;
    int max_primitives_ = 0;
    bool initialized_ = false;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "cucollide CUDA extension (LBVH broadphase + narrow-phase distance / "
              "signed-distance queries).";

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
             "Per-point broadphase: returns [M, 2] int32 cuda tensor of "
             "(query_idx, face_idx) candidate pairs whose face AABB inflated by "
             "``radius`` overlaps the query point. Throws if produced count > max_pairs.",
             py::arg("query_pos"), py::arg("radius"), py::arg("max_pairs"))
        .def("query_edge_edge_pairs", &BVHWrapper::query_edge_edge_pairs,
             "Per-edge broadphase: each query edge is given as 2 endpoint "
             "positions [N, 2, 3]; the BVH leaves are interpreted as mesh "
             "edges. Returns [M, 2] int32 cuda tensor of (q_edge_idx, m_edge_idx) "
             "candidate pairs whose AABB-vs-AABB intersection (with ``radius`` margin) "
             "is non-empty.",
             py::arg("query_edge_pos"), py::arg("radius"), py::arg("max_pairs"));

    m.def("compute_pt_dmin", &cuda_sim::compute_pt_dmin,
          "Narrow-phase distance: per query vertex, atomicMin of the exact "
          "point-triangle distance over all (query_v, mesh_f) candidate pairs. "
          "Returns dmin_v [N_q] float32 cuda; vertices with no candidate pair "
          "retain the sentinel value ``r_init``.",
          py::arg("query_pos"), py::arg("mesh_pos"),
          py::arg("mesh_faces"), py::arg("pairs"),
          py::arg("num_query_verts"), py::arg("r_init"));

    m.def("compute_ee_dmin", &cuda_sim::compute_ee_dmin,
          "Narrow-phase distance: per query edge, atomicMin of the exact "
          "edge-edge distance over all (query_e, mesh_e) candidate pairs. "
          "Returns dmin_eg [E_q] float32 cuda.",
          py::arg("query_pos"), py::arg("query_edges"),
          py::arg("mesh_pos"), py::arg("mesh_edges"),
          py::arg("pairs"), py::arg("num_query_edges"), py::arg("r_init"));

    m.def("compute_pt_dmin_face_side", &cuda_sim::compute_pt_dmin_face_side,
          "Narrow-phase distance (face-side): per query face, atomicMin of the "
          "exact point-triangle distance from the mesh's vertices to that query "
          "face. Pairs come from a broadphase that queries mesh verts against the "
          "query-face BVH. Returns dmin_t [F_q] float32 cuda.",
          py::arg("mesh_pos"), py::arg("query_pos"), py::arg("query_faces"),
          py::arg("pairs"), py::arg("num_query_faces"), py::arg("r_init"));

    m.def("compute_pt_signed_distance", &cuda_sim::compute_pt_signed_distance,
          "Per query vertex, the closest-face point-triangle signed distance + "
          "outward CCW normal. Two-pass: pair-side atomicMin packs (d², face_id) "
          "into uint64 to find the closest face; per-vertex pass recovers signed "
          "distance (positive outside, negative inside) and unit outward normal. "
          "Vertices with no candidate within the broadphase search radius receive "
          "(sd=+inf, normal=(0,0,0), face_id=-1). "
          "Returns (signed_dist [N_q], normal [N_q, 3], best_face_id [N_q]).",
          py::arg("query_pos"), py::arg("mesh_pos"),
          py::arg("mesh_faces"), py::arg("pairs"),
          py::arg("num_query_verts"));
}
