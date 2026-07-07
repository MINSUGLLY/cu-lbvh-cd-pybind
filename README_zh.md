# cucollide

**基于 PyTorch 的 GPU BVH 宽阶段碰撞检测 + IPC 屏障碰撞力。**

`cucollide` 是一个自包含的 CUDA 扩展，面向布料 / 可变形体仿真中的碰撞处理。
它完全在 GPU 上对三角网格构建线性 BVH（LBVH）、执行宽阶段（broadphase）查询，
并用解析的点-三角形 / 边-边距离梯度计算 [IPC](https://ipc-sim.github.io/)
风格的对数屏障惩罚力 —— 全程通过 PyTorch tensor 交互，热路径零 CPU↔GPU 拷贝。

[English README](README.md)

## 特性

- **高效 LBVH**（[Karras 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)）——
  Morton 码基数排序 + 并行拓扑构建 + 自底向上 AABB 传播；每帧从头重建，
  动态网格无额外代价。
- **宽阶段查询** —— 顶点 vs 面片 AABB、边 vs 边 AABB，带 `d_hat` 激活边距，
  输出紧凑的 `(i, j)` 候选对。
- **IPC 屏障力** —— 覆盖点-三角形 7 种、边-边 9 种最近特征构型的解析 `d²`
  梯度（公式与 [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) 一致）：
  - 单侧（布料 vs 运动学碰撞体）：`MeshCollider`
  - 双侧、满足牛顿第三定律的散射（布料自碰撞）：`SelfCollision`
- **OGC 信赖域** —— 逐图元最小距离查询（`query_dmin`）与位移上界 /
  穿透恢复工具，实现 "Offset Geometric Contact"（Chen et al., SIGGRAPH 2025）。
- **PyTorch 原生** —— tensor 进、tensor 出，可直接嵌入深度学习管线。

## 安装

环境要求：

- Linux + NVIDIA GPU
- PyTorch ≥ 1.13（CUDA 版，先从 [pytorch.org](https://pytorch.org) 安装）
- CUDA toolkit（`nvcc`），**版本需与 PyTorch 的 CUDA 版本匹配**
- `ninja`（`pip install ninja`，加速编译）
- `trimesh`（可选，仅 `make_sphere_collider` / `make_collider_from_obj` 需要）

```bash
git clone https://github.com/USER/cucollide
cd cucollide
pip install . --no-build-isolation
```

`--no-build-isolation` 保证针对你已安装的 torch 编译，而不是拉取一个可能
不匹配的 wheel。构建 docker 镜像等需指定目标架构时，设置
`TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0+PTX"`。

**免安装 / 内嵌使用**：也可以直接把 `cucollide/` 包目录拷进你的项目。
首次 import 时会 JIT 编译 CUDA 源码（1–3 分钟，之后走
`~/.cache/torch_extensions` 缓存）。

验证：

```bash
python -c "import cucollide; print(cucollide.__version__)"
python tests/test_corners.py       # ~70 个数值与边界用例
```

## 快速上手

```python
import torch
from cucollide import MeshCollider, enumerate_unique_edges

# 碰撞体是三角网格：verts [V, 3] float，faces [F, 3] int。
collider = MeshCollider(verts, faces, kappa=1.0, d_hat=0.005)

cloth_edges = enumerate_unique_edges(cloth_faces)      # [F, 3] → [E, 2]

for frame in range(n_frames):
    collider.set_pose(transform=T_4x4)                  # 刚体位姿更新（或 verts=...）

    # 每个布料顶点上的 IPC 惩罚力，[N, 3]：
    force = collider.compute_force(cloth_pos)                             # 仅 PT
    force = collider.compute_force(cloth_pos, garment_edges=cloth_edges)  # PT + EE
```

布料自碰撞：

```python
from cucollide import SelfCollision

sc = SelfCollision(cloth_faces, kappa=1.0, d_hat=0.005)  # 拓扑在此固定
force = sc.compute_force(cloth_pos)                       # [N, 3]，总和 ≈ 0
```

底层 API（自定义过滤 / 自己写核）：

```python
from cucollide import BVH, compute_ipc_force

bvh = BVH(max_primitives=faces.shape[0])
bvh.build(verts, faces)                                   # 每帧重建
pairs = bvh.query_candidate_pairs(query_pos, d_hat=0.005) # [M, 2] (顶点, 面片)
force = compute_ipc_force(query_pos, verts, faces, pairs, kappa=1.0, d_hat=0.005)
```

可运行示例见 [examples/](examples/)。

## Mesh 输入格式

| 输入 | 形状 / 类型 | 说明 |
|---|---|---|
| 顶点 | `[V, 3]` `float32` CUDA tensor | 其他 dtype / device 由 Python 层自动转换 |
| 面片 | `[F, 3]` `int32` CUDA tensor | 仅三角形；`int64`（torch 默认）自动转换；**F ≥ 2** |
| 边 | `[E, 2]` int tensor | 内部经 `enumerate_unique_edges` 推导；布料侧的边由调用方传入 |

绕序（winding）：只有 `query_signed_distance` / 穿透恢复要求一致的 CCW
外向法线；力和距离与绕序无关。非流形网格、triangle soup 均可。
`d_hat`、`r_search` 及所有距离均为世界单位。

完整规范与设计依据：[docs/mesh_format.md](docs/mesh_format.md)。

## IPC 屏障函数

当平方距离 `d² < d_hat²` 时激活：

```
B(d²)  = -κ (d² − d_hat²)² · log(d² / d_hat²)
B'(d²) = -κ [ 2 (d² − d_hat²) log(d²/d_hat²) + (d² − d_hat²)² / d² ]
```

顶点力 `F = −B'(d²) · ∂d²/∂x`，`d² → 0` 时无界增长（图元永不接触），
`d = d_hat` 处精确为零（C² 连续截断）。`κ`（`kappa`）为刚度；返回的力为
世界单位，除以质量即得加速度。

这是**惩罚**形式：不含完整 IPC 求解器的线搜索 / CCD，单步位移过大时可能
穿透（tunneling）。可配合小步长，或使用内置的 OGC 信赖域截断
（`query_dmin` + `compute_ogc_bound` + `truncate_displacement`）获得
非穿透保证，并用 `query_signed_distance` + `project_out_of_collider`
处理运动学碰撞体压过布料后的恢复。详见 [docs/algorithms.md](docs/algorithms.md)。

## 已知限制

- **仅 CUDA** —— 无 CPU 回退；所有输入须在同一块 GPU 上。
- **仅 float32** —— `d_hat` 小于 ~1e-4 世界单位时 `(d² − d_hat²)` 接近
  float 精度极限；建议场景尺度保持 O(1)。
- **无 CCD** —— 惩罚力可被单步大位移穿透（用 OGC 截断或减小步长）。
- 每个网格需 **F ≥ 2** 个面片（LBVH 至少需要 1 个内部节点）；单三角形
  碰撞体可垫一个远处的哑三角形（见 `tests/test_corners.py`）。
- 核函数运行在**默认 CUDA 流**上；单个 `BVH` 实例非线程安全，
  见 [docs/api.md](docs/api.md#concurrency)。
- 不含摩擦力；力纯为法向屏障。

## 参考文献

- M. Li et al., *Incremental Potential Contact*, SIGGRAPH 2020.
- T. Karras, *Maximizing Parallelism in the Construction of BVHs, Octrees, and
  k-d Trees*, HPG 2012.
- A. Chen et al., *Offset Geometric Contact*, SIGGRAPH 2025.
- [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) —— 距离类型分类与
  梯度公式的参考实现。

## 许可证

[MIT](LICENSE)
