# KernelCompass (ICML 2027) — 最终执行版实验方案与论文改写蓝图（v2.1）

> **版本定调（v2.1 终稿）**：本定稿吸收了两轮外部审校中**全部经代码与上游仓库核实的硬核修正**（M1 实为无损 BF16、Table 2 同性能斜率 2×2 隔离、删去不兼容的双卡 InfraDev、PKB 双起点分区、72 小时 E1/E2 重叠排期与表号校准），同时**坚决保留论文的锋芒与核心差异化**（保留 *System Resource Space* 主线、保留 **5 大学科 6 项 AI4S 在 8 页正文主表**、不浪费预算原地重跑 24h 前已验证的 M1/M2 我方冠军）。

---

## 一、P0 前置框架修补与零 Token 核验（Day 0，0–12h，0 API 费）

在批量付费运行前，完成以下 4 项精准修补与事实核验：

1. **斜率数据链补齐与口径统一（对齐论文支柱二）**：
   - 复用 [inner_loop.py](../src/kernel_optimizer/project/inner_loop.py) 现有 `complete_response()` 计算，将单轴配对从“仅比较相邻试点 `zip(obs, obs[1:])`”升级为**同结构同配置组内全单轴近邻配对**，并支持固定伙伴探测点与点级资源观测绑定；
   - 跨结构改写弃用有重复归因争议的全局单一标量比值 $\eta_k$，改为报告**逐 rank、逐阶段同口径对齐的多维变化向量**（纯净端到端耗时、暴露通信、等待、有效搬运字节、显存峰值、质量误差）。
2. **`evaluation.py` 质量门禁堵漏（已核实真 bug）**：
   - 修复 [evaluation.py](../src/kernel_optimizer/project/evaluation.py#L672-L691)：当 `held_out_validation=true` 时，双 rank 先共识核对留出集参考文件与回调存在性，缺回调、缺参考、空列表或样例 ID/数量不符**一律判 `valid=False`**；用负控测试（错位边界、缺测、空列表、单 rank 返回）冻结裁判。
3. **`hardware_profile.py` 通信证据校准**：
   - 同时记录 NCCL 核与 Host-DDR DMA / `memcpy` 各方向有效搬运字节及非重叠区间；拆分“通信暴露时间长”“实测带宽接近上限”“跨 rank 同步等待”；修复 `profile_delta` 逐 rank 同口径对齐与最慢 rank 切换标注。
4. **M1/M2/M3 事实核验与零 Token 强现成基线补测（0 API 费）**：
   - **M1 重大核实（已查源码）**：[m1_r3_33.89ms_candidate.py](../results/champions/m1_r3_33.89ms_candidate.py#L129-L130) 设置了 `_force_raw = True`，实际发送写入 **`bf16` 原精度缓冲**！核对原运行文件哈希与实际发送模式后，主文可明确强调 **“无损 BF16 Pinned Host-DDR SHM DMA + 精简前反向取得 `3.03×` 加速（满足冻结逐张量容差 `atol=rtol=0.01`）”**；补测调优 bucket 标准 DDP 与多批新输入连续训练轨迹；
   - **M2**：Prefill 补测原生双副本 `DP=2` 基线（且已从存档算出 R2 相对 R1 配对父程序进一步降 **`12.33%`**，`121.626 → 106.624 ms`）；Decode 补测纯 CUDA Graph 对照并核查 R2 实际回放分支（R2 相对 R1 配对父程序进一步降 **`21.72%`**，`270.072 → 211.426 ms`）；
   - **M3**：用可区分左右边界的编号场核对 `world_size=2` 双卡拼接输出与单卡全域周期参考；原始与最终冠军做直接配对 AB/BA（不再跨轮换分母报 `89.95×`）；补测同误差预算简单降采样参考 + 长时/高频未反馈留出初态；
   - 全部项目统一补齐：**冷启动/初始化/编译/图捕获耗时、常驻显存、稳态耗时与摊销曲线**。

---

## 二、预期全部数据、表格与图示产出（ICML 2027 8 页正文 + 附录）

### 主文 6 张核心表 + 3 张核心图（每表 4–5 类基线，零单基线对比）

#### **Table 1：单卡公认基准 SOTA 对比（KernelBench 6 任务 × 3 GPU = 18 组合，✅ 已完成）**
- **对比列（6 列）**：`PyTorch Ref` | `K-Search` | `ShinkaEvolve` | `KernelFoundry` | `KernelBand` | **`KernelCompass`**（18/18 全胜，`1.014×–3.144×`）。
- **口径**：沿用原稿预算与 Tier 0–1 观测说明，并排引用原稿 `tab:cost18(b)` 的 12h 同预算复验与 `tab:ablation_goal(b)` 单卡 Qwen3-4B 目标转移结果，**不重跑 Table 1**；原 A2 单卡小表移入附录。

#### **Table 2 + Fig 2：同原始测量的 2×2 因子机制消融（$S \times P$）与逐 Rank 决策机制图（🆕 核心新增，24 次独立生成）**
- **实验规模**：**2 个异质多卡父程序 × 4 臂 × 3 次独立新会话生成 = 24 次**（父程序 1：计算-通信可重叠 GEMM+Collective，若依赖 NVLink 则该组 12 次放 E2；父程序 2：通信-显存/精度权衡项目，如边界核验通过的 M3 固定 `own_factor=2` 探测 `peer_factor=4/8/16`，或预登记替补为支持分桶的 M1）。
- **严格隔离的四臂可见信息表**（四臂共享同一父程序、全部原始读数、**同一性能斜率 $\Delta J/\Delta\theta$**、同一 4 轴通用策略提示、质量门禁；禁用会内额外测速与诊断，只留无计时正确性检查）：

| 组别 | 名称 | 性能斜率 $\Delta J/\Delta\theta$ + 原始资源读数 | 显式余量与受限维 ($S$) | 固定伙伴资源斜率 $\Delta J/\Delta r_d$ ($P$) | 比较职责 |
|---|---|:---:|:---:|:---:|---|
| **A** | `Timing Slopes + Raw` | ✓ | ✗ | ✗ | 含耗时斜率与原始资源表的强对照 |
| **B** | `+Slack (S)` | ✓ | ✓ | ✗ | `B vs A` 隔离检验 **支柱一（资源松弛表征）** |
| **C** | `+Resource Slopes (P)` | ✓ | ✗ | ✓ | `C vs A` 隔离检验 **支柱二（资源斜率独立贡献）** |
| **D** | **`S + P`** | ✓ | ✓ | ✓ | **`D vs B`（主比较：资源斜率增量）** & `D vs C`（松弛增量） |

- **主指标**：独立复测交付时间比 $T_{\rm delivered}/T_{\rm parent}$ 与对数均值差 $\Delta \log(T_{\rm delivered}/T_{\rm parent})$（无合格改写记 1 并单列失败原因），附逐点分布、实际代码改写分类与 **Fig 2 逐 Rank 决策到时间线机制剖面图**。

#### **Table 3：2026 公开多卡算子/融合基准 — `ParallelKernelBench` × 2026 多卡 SOTA（🆕 核心新增，22–26 次）**
- **基准**：`togethercomputer/ParallelKernelBench`（明确标注双卡子集，预登记冻结题号与形状，按两区独立计分，绝不混算不同起点的分母）：
  - **区 A（PyTorch + NCCL 共同起点，6 题覆盖 GEMM+AR/AG/RS、不规则通信、SP、非 LLM 分布式 FFT/图计算，主表在 `E2 NVLink`）**：`PyTorch+NCCL Ref` | `Vanilla Agent` | `ShinkaEvolve` | **`KernelCompass`**（18 次搜索）。
  - **区 B（CUDA + NCCL 共同起点，2–4 题，在 `E2 NVLink` 正面公平对决 `CUCo`）**：`CUDA+NCCL Ref` | **`CUCo`** (`UT-InfraAI/cuco`, `arXiv:2603.02376`) | **`KernelCompass`**（4–8 次搜索）。
  - *(可选扩展：`E1 PCIe` 放宽实现空间的结果单列附录/子表，不与 E2 主表混算。)*

#### **Table 4：多卡端到端项目级评测（ML 已有核心成果 + 强现成基线 + 条件公开项目基准）**
- **Table 4a（`M1` DDP 无损 BF16 训练 + `M2` `Qwen3-4B TP2` Prefill / Decode 多阶段）**：
  - 保留已实测的 **M1 (`3.03×` 无损 BF16)**、**M2-Prefill (`7.68×`, R2 再降 `12.33%`)**、**M2-Decode (`7.46×`, R2 再降 `21.72%`)** 冠军结果（经 P0 哈希与强基线复测验收）；
  - 补齐 0-token 强现成手工/编译器基线（调优 DDP / `DP=2` / 纯 CUDA Graph / `torch.compile`）+ 同预算 **`Vanilla Agent`**（3 次搜索）+ 条件 **`InfraRSI`**（M1 1 次，烟测通过即跑）。
- **Table 4b（条件公开多卡项目级基准）**：
  - 仅保留 **`ServerBench` 1 道官方 2×L40 任务（`Qwen3.5-9B`）**：`HF Baseline` | `vLLM` | `Vanilla` | **`KernelCompass`**（需确认能租到 `2×L40` 且 KC 闭环实际参与，约 18 双卡机时；若硬件不齐则果断延后，绝不强凑不匹配的双卡 `InfraDev`）。

#### **Table 5：五大学科 × 6 项 AI4S 跨领域泛化主表（🆕 坚持保留在 8 页正文！15 次搜索）**
- 逐行明确标注来源属性（`真实开源仓库` / `官方提取子模块` / `自建受控算例`）与卡数，配齐 **4–5 列基线**（`Ref` | `torch.compile` | `Vanilla` | `ShinkaEvolve`（3 项代表）| **`KernelCompass`**，S2.1 附 NVIDIA `cuEquivariance` 人工专家参考）：

| 学科大类 | 任务名称 | 来源属性 | 卡数 | 严格物理/数值门禁 | 对比方法 |
|---|---|---|---:|---|---|
| **1. 流体/PDE** | **S1.1** `neuraloperator` 3D FNO | 真实开源仓库 | 1 | 未见流场 `relL2 ≤ 0.01` | `Ref / compile / Vanilla / Shinka* / KC` |
| | **S1.2** 3D PDE 多卡 Halo (M3 核验版) | 自建受控算例 | 2 | 周期边界校验 + 独立未见初态 `NRMSE` | `Ref / 简单降采样 / Vanilla / Shinka* / KC` |
| **2. MD/材料** | **S2.1** `mace-torch` 等变原子力场 | 真实开源仓库 | 1 | 能量 & $F=-\nabla E$ 容差（附 `cuEquivariance` 上限） | `Ref / compile / Vanilla / Shinka* / KC` |
| **3. 量子/化学** | **S3.1** `lanl/PYSEQM` SCF（或 `quimb` PEPS 替补） | 真实开源仓库 | 1 | 自洽电子能量 `<1e-5 eV` | `Ref / compile / Vanilla / KC` |
| **4. 结构生物** | **S4.1** `OpenFold` 2-GPU DAP Evoformer | 官方提取子模块 | 2 | Pair/MSA 容差门禁 | `Ref / compile / Vanilla / KC` |
| **5. 气象/成像** | **S5.1** `NVIDIA/makani` 2-GPU SFNO（或 `torchkbnufft` 替补） | 真实开源仓库 | 2 | 多步预报 `relL2` + 能量谱保真 | `Ref / compile / Vanilla / KC` |

#### **Table 6 / Fig 3：跨环境适配四格矩阵（`E1: 2×4090 PCIe` ↔ `E2: 2×NVLink`）+ 对称目标机调参 + 同机 NCCL 路径敏感性（🆕 核心新增，3 次 E2 搜索 + 0-token 重放）**
- 选取 3 项具同协议 E1 结果的多卡任务（`M1`、`M2`、`S5.1` 或核验版 `S1.2`），在 E2 上独立搜索 $C_2$，在 E1 和 E2 上各自复测四格（`本地解` vs `固定移入`），并对存在有效参数轴的结构做**本地与移入对称调参**；
- 同机传输路径敏感性验证：在 E2 上固定两份语义等价代码（依赖 NCCL vs 降低 NCCL 依赖），对比默认与 `NCCL_P2P_DISABLE=1` 下的实际传输路径与耗时变化。

---

## 三、论文相对 [main.tex](file:///D:/Pyhon_projects/opop/paper/review/final/paper/source/main.tex)（v10）的逐节改动地图

- **Title & Abstract**：保留并升级为 ***KernelCompass: Traversing the Feasible System Resource Space Toward Task-Contracted Objectives***（§3.1 一句话厘清硬合法约束与实测松弛估计）；摘要突出三支柱统一、多卡 2×2 机制因果证据、PKB/端到端加速与 5 学科 AI4S + 跨环境泛化。
- **§1–§2（Intro & Related Work）**：保留原三支柱骨架；新增 2026 多卡/AI-for-Infra 综述段（PKB / CommBench / ServerBench / RSIBench-Infra / Infrathon / InfraDev / LMSysDojo / CUCo / RedRSI / InfraRSI / μSmith / ATTUNE）。
- **§3 Method（5 小节结构不变）**：升级分层观测（Tier 0–1 / 2–3）+ 7 维松弛矩阵（含 NCCL+DMA 有效字节）+ 组内全单轴配对斜率与多维父子变化向量 + 4 轴通用资源交换语义 + 严格非空物理/留出契约。
- **§4 Experiments（ICML 8 页正文精炼编排）**：
  - `§4.1` Setup（双硬件 + 分层观测说明 + 统一预算与独立复测）；
  - `§4.2` Single-GPU Foundation（~1 页：保留 Table 1 18/18 与单卡 Qwen3-4B 要点，L2:32 进附录）；
  - `§4.3` Mechanism Ablation（~1.2 页：**Table 2 2×2 $S\times P$ + Fig 2 逐 Rank 机制图**）；
  - `§4.4` Multi-GPU Public Benchmarks & End-to-End ML（~1.5 页：**Table 3 PKB + CUCo** + **Table 4 M1/M2 + 条件 ServerBench**）；
  - `§4.5` Cross-Disciplinary AI4S & Environment Adaptation（~1.8 页：**Table 5 五大学科 6 项 AI4S 主表** + **Table 6/Fig 3 `E1↔E2` 适配与 P2P 敏感性**）。
- **§5 Conclusion & Appendix**：按 ICML 2027 规范（8 页正文 + 同 PDF 附录 + 更新 AI Disclosure Statement）；附录完整保留原单卡附录，新增 **已有 A1（多卡反馈系统配置对比）**、**已有 A2（Tier 0–1 vs Tier 2–3 系统组合对比）**、R5 完整匿名决策追踪样例与全量冷启动/稳态/失败/费用总账。

---

## 四、72 小时重叠并行排期（约 66–70 单元主体，E1/E2 重叠 24h）

| 时间窗 | 在线硬件 | 任务分配（严格 ≤80% 可用机时） | 备注 |
|---|---|---|---|
| **0–12 h** | 本地 + 1×`2×4090` | **P0**：3 处代码修补 + M1 哈希/BF16 核验 + M3 边界校验 + M1/M2/M3 零 Token 强基线 + 2×2 隔离包验收 | 0 API 费；全部冻结后放行 |
| **12–24 h** | **3×`2×4090` (E1)** + **1–2×`2×NVLink` (E2)** | **Phase 1 烟测**：并行安装/烟测 `PKB`、`CUCo`、`ShinkaEvolve`、`InfraRSI`、5 学科 6 项 AI4S，走通首例闭环测实测均耗 | 淘汰不可运行项，冻结最终分母 |
| **24–56 h** | **3×`2×4090` (E1)** | • **4090-A**：Table 2 消融（E1 父程序 12 次）+ M1/M2 `Vanilla`（3 次）+ `InfraRSI`（1 次）<br>• **4090-B**：Table 5 AI4S 5 学科 6 项 × (`Vanilla` + `KC` = 12 次) + `torch.compile`<br>• **4090-C**：Table 5 抽 3 项补 `ShinkaEvolve`（3 次）+ 预留重跑/扩展机动池 | 56h 时释放 2 台 4090，**保留 1 台 4090 直到 `E2→E1` 反向重放完毕！** |
| **32–62 h** *(与 E1 重叠 24h!)* | **2×`2×A100/H100 NVLink` (E2)** *(+ 可选 1×`2×L40`)* | • **NVLink-A**：Table 3 `PKB` 6 题 × 3 方法（18 次）+ `CUCo` 共同 CUDA 起点 2–4 题（4–8 次）<br>• **NVLink-B**：Table 2 消融（NVLink 父程序 12 次）+ Table 6 三项 E2 镜像（3 次）<br>• *(可选独立 `2×L40`：18h 并行跑完 `ServerBench` `Qwen3.5-9B` 1 题)* | 62h 完成全部生成搜索 |
| **62–72 h** | 留存 1×E1 + 1×E2 | 全部冻结代码独立复测、双向 `E1↔E2` 固定重放与对称目标机调参、同机 `NCCL_P2P_DISABLE` 敏感性、统一汇总归档 | 完成后全部关机 |

- **总新增量**：主体 **67–71 次**搜索/生成（加可选 `ServerBench` 2 次 = 69–73 次）；API 费用按实测账单口径预估约 **800–1,300 RMB**（智谱 + 胜算云双 `GLM-5.3-max` 通道在各方法与四臂内**均衡分流**，绝不把供应商与单一方法绑定）。
