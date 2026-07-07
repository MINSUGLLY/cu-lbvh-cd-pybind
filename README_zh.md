# cucollide

**面向 PyTorch tensor 的 GPU LBVH 宽阶段 + 窄阶段点-三角形 / 边-边距离 +
带符号距离（穿透）查询。仅做检测。**

`cucollide` 是一个自包含的 CUDA 扩展，用于**通用网格碰撞检测**。它完全在 GPU 上
对三角网格构建线性 BVH（LBVH），然后把点 —— 或另一个网格 —— 与之查询：

- 无符号**点-三角形**距离；
- 无符号**边-边**距离；
- **带符号距离**（穿透深度）及外向表面法线；
- 原始宽阶段候选对。

全程 tensor 进、tensor 出，热路径零 CPU↔GPU 拷贝。

[English README](README.md)

## 特性

- **高效 LBVH**（[Karras 2012](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees)）——
  Morton 码基数排序 + 并行拓扑构建 + 自底向上 AABB 传播；每次调用从头重建，
  动态网格无额外代价。
- **点-三角形距离** —— 对每个查询点，返回到搜索半径内任意网格面片的最小无符号
  距离（`query_distance`）。
- **带符号距离 + 法线** —— 最近面片的带符号距离（内部为负，外部为正），外加单位
  外向法线和命中面片 id，是类 SDF 的穿透查询（`query_signed_distance`）。
- **边-边距离** —— 对每条查询边，返回到任意网格边的最小无符号距离
  （`query_edge_distance`）。
- **面侧距离** —— 对查询网格的每个面片，返回*本*网格顶点到该面片的最小距离，
  可捕捉点侧查询漏掉的“尖顶点 vs 面片”接触（`query_face_distance`）。
- **原始宽阶段** —— 直接来自 BVH 遍历的 `(点, 面片)` 与 `(边, 边)` 候选对，紧凑为
  `[M, 2]` tensor（`query_candidate_pairs`）。
- **底层 BVH** —— 裸 `BVH` 类（构建、逐点 / 逐边查询、场景 AABB）以及窄阶段距离核，
  供想自带过滤逻辑的调用方使用。
- **PyTorch 原生** —— tensor 进、tensor 出，可直接嵌入 tensor 管线。

## 安装

本项目面向**现代 GPU 上的 CUDA 12.8 + PyTorch cu128**。特别地，RTX 5090 /
`sm_120`（Blackwell）需要 **CUDA ≥ 12.8** 与 **torch cu128** wheel；更旧的
toolkit 无法生成 `sm_120` 代码。

推荐用一个 conda 环境提供 CUDA 12.8 toolkit 和兼容编译器，再用 pip 安装 torch 与
纯 Python 依赖：

```bash
conda create -n cucollide -c conda-forge python=3.11
conda install -n cucollide -c nvidia -c conda-forge cuda-toolkit=12.8 gxx_linux-64=13

# 下面的 pip 步骤请使用该环境的 python
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install ninja trimesh pytest

# 针对你已安装的 torch 编译并安装扩展
TORCH_CUDA_ARCH_LIST=12.0 pip install . --no-build-isolation
```

- `--no-build-isolation` 保证针对你已安装的 torch 编译，而不是拉取一个可能不匹配的
  wheel。
- `TORCH_CUDA_ARCH_LIST=12.0` 面向 `sm_120`（RTX 5090 / Blackwell）；其他 GPU 请
  相应调整（例如 Ampere 用 `8.6`、Ada 用 `8.9`、Hopper 用 `9.0`）。
- `trimesh` 只被 examples / tests 使用，库本身不依赖它
  （`cucollide` 接收普通的 `(verts, faces)` 张量——网格加载由调用方负责）。

**JIT 回退（免安装）**：也可以直接把 `cucollide/` 包目录拷进你的项目。首次 import
时会 JIT 编译 CUDA 源码（1–3 分钟，之后走 `~/.cache/torch_extensions` 缓存）。设置
`CUCOLLIDE_FORCE_JIT=1` 可跳过预编译二进制，始终从源码 JIT 编译。

验证：

```bash
python -c "import cucollide; print(cucollide.__version__)"   # 0.2.0
python tests/test_corners.py                                 # 边界用例测试
```

## 快速上手

```python
import torch
from cucollide import MeshCollider

# 碰撞体是三角网格：verts [V, 3] float，faces [F, 3] int（F >= 2）。
collider = MeshCollider(verts, faces)                 # device="cuda"

# 每帧更新位姿 —— 刚体 4x4 变换（绝对，相对 rest）……
collider.set_pose(transform=T_4x4)
# ……或显式覆盖顶点，或纯平移：
# collider.set_pose(verts=deformed_verts)
# collider.translate(torch.tensor([0.0, 0.1, 0.0], device="cuda"))

# 对一批查询点 [N, 3] 求无符号 点 -> 网格 距离。
# 搜索半径 r_search 内没有面片的点取 r_search 作为哨兵值。
dist = collider.query_distance(points, r_search=0.05)         # [N] float32

# 带符号距离（穿透）+ 外向法线 + 命中面片 id。
# sd < 0 表示点在（CCW 绕序的）网格内部。
sd, normal, face_id = collider.query_signed_distance(points, r_search=0.05)
inside = sd < 0                                                # [N] bool
```

底层路径 —— 自带宽阶段过滤 / 自己写核：

```python
from cucollide import BVH, compute_pt_dmin, compute_pt_signed_distance

bvh = BVH(max_primitives=faces.shape[0])
bvh.build(verts, faces)                                        # 每帧重建
pairs = bvh.query_candidate_pairs(points, radius=0.05)         # [M, 2] (点, 面片)
dist  = compute_pt_dmin(points, verts, faces, pairs, points.shape[0], 0.05)
sd, normal, face_id = compute_pt_signed_distance(points, verts, faces, pairs, points.shape[0])
```

可运行示例见 [examples/](examples/)。

## Mesh 输入格式

| 输入 | 形状 / 类型 | 说明 |
|---|---|---|
| 顶点 | `[V, 3]` `float32` CUDA tensor | 其他 dtype / device 由 Python 层自动转换 |
| 面片 | `[F, 3]` `int32` CUDA tensor | 仅三角形；`int64`（torch 默认）自动转换；**F ≥ 2** |
| 边 | `[E, 2]` int tensor | 内部经 `enumerate_unique_edges` 推导；查询侧的边由调用方传入 |

绕序（winding）：只有 `query_signed_distance` **要求**一致的 CCW 外向法线 ——
无符号距离与绕序无关。非流形网格、triangle soup 均可。`r_search` 及所有距离均为
世界单位。

## API 概览

| 符号 | 用途 |
|---|---|
| `MeshCollider(verts, faces, device="cuda")` | 高层碰撞体；`.set_pose()`、`.translate()`、`.query_distance()`、`.query_edge_distance()`、`.query_face_distance()`、`.query_signed_distance()`、`.query_candidate_pairs()`、`.mesh_edges()` |
| `BVH(max_primitives)` | 裸 LBVH；`.build()`、`.query_candidate_pairs()`、`.query_edge_edge_pairs()`、`.scene_aabb()` |
| `enumerate_unique_edges(faces)` | `[F, 3]` → 去重后的 `[E, 2]` |
| `compute_pt_dmin` | 底层：候选对上的点-三角形最小距离 |
| `compute_ee_dmin` | 底层：候选对上的边-边最小距离 |
| `compute_pt_dmin_face_side` | 底层：面侧点-三角形最小距离 |
| `compute_pt_signed_distance` | 最近面片带符号距离 + 法线 + 面片 id |

查询语义（均为 `MeshCollider` 方法，所有距离为世界单位）：

| 方法 | 输入 | 输出 |
|---|---|---|
| `query_distance(points, r_search=0.05)` | `[N, 3]` 点 | `[N]` 无符号 点→网格 距离（哨兵 `r_search`） |
| `query_signed_distance(points, r_search=0.05)` | `[N, 3]` 点 | `(sd [N], normal [N, 3], face_id [N])`；无候选 → `(+inf, (0,0,0), -1)` |
| `query_edge_distance(edge_points, edges, r_search=0.05)` | `[P, 3]` + `[E, 2]` | `[E]` 无符号 边→网格边 距离；网格边数 < 2 时抛异常 |
| `query_face_distance(query_verts, query_faces, r_search=0.05)` | `[Vq, 3]` + `[Fq, 3]`（Fq ≥ 2） | `[Fq]` 本网格顶点到每个查询面片的最小距离 |
| `query_candidate_pairs(points, radius)` | `[N, 3]` 点 | `[M, 2]` `(point_idx, face_idx)` 宽阶段候选对 |

完整参考（含形状与语义）：[docs/api.md](docs/api.md)。

## 性能说明

- BVH 每次 `build()` **完全重建** —— 一条 O(n) 的 GPU 流水线，代价足够低
  （现代 GPU 上 10⁴–10⁵ 面片亚毫秒级），无需 refit vs. rebuild 的取舍。
- 缓冲区在 `BVH(max_primitives=...)` 时一次性分配；每帧重建与查询除输出 tensor 外
  不再分配。
- 宽阶段输出经单个原子计数器紧凑；候选对数量回读是每次查询唯一的主机同步。
- 全程 `float32`（`cuda_common.cuh` 中的 `Scalar`）；以 `--use_fast_math` 编译。

## 项目结构

```
cucollide/
├── cucollide/
│   ├── __init__.py          公开 API 再导出
│   ├── bvh.py               BVH Python 封装
│   ├── collider.py          MeshCollider + 工厂函数
│   └── _ext/
│       ├── __init__.py      预编译二进制加载器 + JIT 回退
│       └── sources/
│           ├── binding.cpp        pybind11 模块
│           ├── cuda_common.cuh    Scalar、AABB、错误宏
│           ├── bvh.{cu,cuh}       Karras LBVH 构建
│           ├── broadphase.cu      BVH 遍历核（PT & EE）
│           ├── distance.cuh       d² 图元（PT & EE，所有区域）
│           ├── dmin.cu            逐图元最小距离核
│           └── closest_point.cu   最近面片带符号距离 + 法线
├── docs/                    mesh 格式、算法、API 参考
├── examples/                可运行示例
├── tests/                   边界与数值测试套件
├── setup.py, pyproject.toml
└── README.md, README_zh.md, LICENSE
```

## 已知限制

- **仅 CUDA** —— 无 CPU 回退；所有输入须在同一块 GPU 上（或可迁移到）。
- **仅 float32** —— `r_search` 小于 ~1e-4 世界单位时接近 float 精度极限；
  建议场景尺度保持 O(1)。
- 每个网格需 **F ≥ 2** 个面片（LBVH 至少需要 1 个内部节点）；实质单三角形的网格
  可垫一个远处的哑三角形（见 `tests/test_corners.py`）。
- `query_signed_distance` 需要**一致 CCW 绕序、外向定向**的网格；对非流形或绕序
  不一致的输入，符号未定义。
- 核函数运行在**默认 CUDA 流**上；单个 `BVH` 实例非线程安全，
  见 [docs/api.md](docs/api.md#concurrency)。
- **多 GPU / 非默认流**尚未加保护 —— 请在单 GPU 的默认流下使用。高层
  `MeshCollider` / `BVH` 路径会校验网格索引，并在 CUDA 错误时抛出可捕获的异常。

## 已验证事实

- **仅 float32**（`cuda_common.cuh` 中的 `Scalar`）。
- 需 **F ≥ 2** 个面片 —— LBVH 至少需要一个内部节点；单三角形请垫一个远处哑三角形。
- CCW 绕序只对 `query_signed_distance` 有影响。
- Karras LBVH 拓扑以及所有点-三角形 / 边-边的距离类型分类器与距离函数均已验证正确。

## 参考文献

- T. Karras, *Maximizing Parallelism in the Construction of BVHs, Octrees, and
  k-d Trees*, HPG 2012.

## 许可证

[MIT](LICENSE)
