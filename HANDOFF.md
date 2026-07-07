# cucollide 接手文档（开发交接）

> 面向在本项目目录里用 Claude Code 继续开发的人。读完这一份 + [KNOWN_ISSUES.md](KNOWN_ISSUES.md) 即可接手。
> 最后更新：2026-07-06。

---

## 0. 一句话背景

这是从原 `collision/collision/`（GarmentFormer 项目里的 BVH+IPC CUDA 碰撞模块）
抽取出来的**独立可开源包**，目标是让 Python 用户 `pip install` 后方便调用。
功能：GPU 上的 LBVH 宽阶段 + IPC 对数屏障惩罚力（点-三角形 PT、边-边 EE），
外加 OGC 信赖域工具。tensor 进 / tensor 出，热路径零 CPU↔GPU 拷贝。

原始代码仍在 `../collision/`，**未改动**；所有改动只落在本 `cucollide/` 副本里。

---

## 1. 当前状态一览

| 类别 | 状态 |
|---|---|
| 包结构 / 打包（setup.py、pyproject、JIT 回退） | ✅ 完成 |
| 文档（README 中英、docs/、examples/、API） | ✅ 完成 |
| 深度代码审查（6 维度，55 条发现，94/98 验证确认） | ✅ 完成 → 见 [KNOWN_ISSUES.md](KNOWN_ISSUES.md) |
| mesh 格式评估 | ✅ 完成 → 见 [docs/mesh_format.md](docs/mesh_format.md) |
| 零风险加固（见 §3） | ✅ 已应用 |
| 高价值但需编译验证的修复（见 §4） | ⏳ 待办，配方已写好 |
| **在真实 GPU 上编译 + 跑测试** | ❌ **还没做**（本机无 torch/nvcc） |

**⚠️ 最重要的前提**：编写环境里**没有 torch / nvcc**（只有一块 RTX 5090 裸卡），
所以**所有代码从未被编译或运行过**。§3 的已应用改动是逐条静态复核的，但
必须在有 GPU 的环境里先编译 + 跑测试才能信任。**这就是你的第一步。**

---

## 2. 接手第一步：建环境 → 编译 → 跑测试

```bash
# 1. 装一个和你 CUDA 版本匹配的 torch（从 pytorch.org 选对应 cu 版本）
pip install torch --index-url https://download.pytorch.org/whl/cu124   # 举例
pip install ninja trimesh pytest

# 2. 编译安装（--no-build-isolation 保证用你已装的 torch 编译）
cd cucollide
pip install . --no-build-isolation
#   若编译失败：先看是不是 §3 里我改过的 C++ 文件有笔误（我无法在此编译验证）
#   重点检查 _ext/sources/cuda_common.cuh 的宏、broadphase.cu、dmin.cu、closest_point.cu

# 3. 冒烟测试
python -c "import cucollide; print(cucollide.__version__)"
python tests/test_corners.py          # ~70 个数值 + 边界用例，应全绿
python examples/01_sphere_collider.py  # 端到端跑一遍
```

如果 `pip install .` 编译不过，先怀疑我改的 4 个 CUDA 文件（§3）。可用
`CUCOLLIDE_FORCE_JIT=1 CUCOLLIDE_VERBOSE_BUILD=1 python -c "import cucollide"`
看完整 nvcc 报错。

---

## 3. 我已经应用的改动（零风险加固，需编译验证）

这些是审查里**高严重度 + 局部 + 低编译风险**的项，我已改在本副本：

- **`_ext/sources/cuda_common.cuh`** — `CUDA_CHECK`/`CHECK_KERNEL_ERROR` 从
  `std::abort()`（杀进程）改为 `throw std::runtime_error`（pybind 转成 Python
  `RuntimeError`）。加了 `<stdexcept>` `<string>`。
- **`_ext/sources/broadphase.cu`** — pair 写入守卫 `slot < max_pairs` →
  `slot >= 0 && slot < max_pairs`（防 int 计数器溢出后负 slot 越界写）；
  host 端 `host_count >= 0 && ...`。
- **`_ext/sources/dmin.cu`（5 处）+ `closest_point.cu`（1 处）** — 距离计算后
  加 `if (!((float)d2 >= 0.0f)) return;`，跳过 NaN（否则 `fmaxf(NaN,0)=0` 会
  赢下 atomicMin，把 NaN 写进布料位置）。
- **Python 层索引校验**（`collider.py` 新增 `_validate_indices` + 接到
  `MeshCollider.__init__` / `compute_force` / `query_dmin`；`self_collision.py`
  用 `_max_vert_idx` 每帧 O(1) 校验；`bvh.py` 的 `build` 加范围检查）——越界
  面/边索引现在抛 `ValueError`，而不是让 CUDA context 崩溃。
- **`ogc.py`** — 删掉指向不存在的 `compute_self_ogc_bound` 的悬空 docstring。
- **打包** — `setup.py` 用 `CUDAExtension('cucollide._C')`；`_ext/__init__.py`
  先找预编译 `_C`、否则 JIT（改名 `cucollide_jit`，默认静默）；`binding.cpp`
  的 `m.doc()` 已改名。

> 复核方式：`git diff`（如果你已 `git init`）或对照 `../collision/collision/` 原文件。

---

## 4. 下一步开发优先级（待办，配方都在 KNOWN_ISSUES.md）

按「发布前必须 / 应该 / 可选」排序。每条在 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)
里有精确的 file:line + 现成补丁配方。

**发布前必须（否则库只在 cuda:0 默认流下安全 / 会静默算错）：**
1. **C2 — 默认流 + 无 CUDAGuard**（`bvh.cu`/`broadphase.cu`/`ipc_force.cu`/
   `dmin.cu`/`closest_point.cu` 每个 `<<<>>>`、两个 cub 调用、所有 `cudaMemcpy`）。
   机械但量大（~1 天）：加 `c10::cuda::CUDAGuard` + `getCurrentCUDAStream()`，
   cub 传 stream，`cudaMemcpyAsync`。**这是头号项。**
2. **C4 — 近平行边 `d²=0` → NaN/爆力**（`distance.cuh` 阈值 `1e-20` vs `1e-16`
   不一致）。改 `line_line` 的守卫用相对阈值并回退到 point-line。
3. **M3 — 退化/薄片三角形 `d²=0` + `1/n2` 除零 NaN**（`distance.cuh:92,177`）。
4. **M1(raw) — raw kernel 的 `pairs`/index 不校验**。用户自建 pairs 会越界写；
   加 host `TORCH_CHECK` 或 kernel 内 `if(idx<0||idx>=n) return;`（可加
   `validate=True` 开关）。

**应该做：**
5. M4 零长度边低估距离；M2 单面 BVH 静默返回空；M5 BVH rule-of-three + init
   泄漏；M6 signed-distance 用面平面而非最近特征；M8 dmin/closest_point 缺
   contiguity/shape 检查；M11 OGC 保证被静默削弱；M10 `compute_force` 无
   `max_pairs` 出口。

**可选 / 打磨：** N1–N13（stack 守卫、`__threadfence`、NaN 语义统一、相对
epsilon、`--use_fast_math` 收窄、删 `distance.cuh:417` 死代码、float32 精度
文档、device 误拷贝告警、BVH primitive-kind 标记等）。

**建议节奏**：先把环境跑通（§2）→ 确认已应用改动编译过、测试绿 → 再逐条
挑 §4 的项，**每改一条 CUDA 就重编译 + 跑一遍 `test_corners.py`**（因为原作者
没法在编写环境编译，回归测试是你唯一的安全网）。

---

## 5. 目录结构与关键文件

```
cucollide/
├── HANDOFF.md            ← 本文件
├── KNOWN_ISSUES.md       ← 审查全量结论 + 修复配方（最重要的配套文档）
├── README.md / README_zh.md
├── setup.py / pyproject.toml     ← 打包（发布前需改占位符，见 §7）
├── cucollide/
│   ├── __init__.py       公共 API 再导出（改 API 时同步这里）
│   ├── bvh.py            BVH 封装（已加索引校验）
│   ├── collider.py       MeshCollider + 工厂 + _validate_indices（已加校验）
│   ├── self_collision.py SelfCollision（已加 _max_vert_idx 校验）
│   ├── ogc.py            OGC 纯 Python/torch 工具
│   └── _ext/
│       ├── __init__.py   预编译-then-JIT 加载器
│       └── sources/      ← CUDA 源码（§3 改过 4 个，§4 待改在这里）
├── docs/                 mesh_format / algorithms / api
├── examples/             01 球碰撞 / 02 自碰撞 / 03 底层 BVH
└── tests/test_corners.py 回归测试（你的安全网）
```

改动约定：加 CUDA kernel → 在 `binding.cpp` 绑定 → 在 `_ext/__init__.py` 导出
→ 在 `cucollide/__init__.py` 再导出 → 在 `docs/api.md` 补文档 → 在
`test_corners.py` 加用例。

---

## 6. 设计决策 & 坑（别重新纠结这些）

- **已验证正确、不用动**：Karras LBVH 拓扑、全部 PT(7)/EE(9) 距离梯度（对有限
  差分 ~5e-10）、`atomicMinFloat` CAS、uint64 打包、`SelfCollision` 的 `a<b`
  EE 去重、dmin 的 `min(dist,r_init)` 语义。细节见 KNOWN_ISSUES 末尾「Verified
  sound」。
- **float32-only**：`Scalar` 硬编码在 `cuda_common.cuh`；`d_hat` 低于 ~1e-4
  世界单位会有精度问题；场景保持 O(1)（米级）。
- **F ≥ 2**：LBVH 需要至少 1 个内部节点；单三角形碰撞体要垫远处哑三角形。
- **绕序**：只有 `query_signed_distance` 依赖一致 CCW 外向法线；力/距离与绕序
  无关。
- **惩罚力、无 CCD**：大步长会穿透，配 OGC 截断或小步长。
- `set_pose(transform)`/`translate` 是**相对 rest 的绝对位姿**，不是累积。

---

## 7. 开源发布前的清理项（占位符 / 决策）

- [ ] `pyproject.toml`：把 `USER`（仓库 URL）和 `authors` 换成真实信息。
- [ ] `LICENSE`：`Copyright (c) 2026 cucollide contributors` 换成你/团队。
- [ ] 决定 `--use_fast_math`：屏障 `logf` 靠近极点、退化 sign 判断处 fast-math
      误差最大（N5）。建议默认关、用 env var 开。
- [ ] JIT 扩展名嵌入 `__version__`，避免跨版本 `TORCH_EXTENSIONS_DIR` 缓存冲突。
- [ ] 决定是否发布 wheel 矩阵（torch×CUDA，`TORCH_CUDA_ARCH_LIST`）。
- [ ] 若不想把中文接手文档放进公开仓库：把 `HANDOFF.md` 加进 `.gitignore`。

---

## 8. 审查产物在哪（可追溯）

本次 6 维度审查工作流的 agent transcript 在
`~/.claude/projects/-home-bytedance-project-collision-collision/.../subagents/workflows/wf_cf009631-740/`；
提取脚本和汇总在会话 scratchpad（临时目录，可能已清）。结论已固化进
[KNOWN_ISSUES.md](KNOWN_ISSUES.md)，无需再回看 transcript。
