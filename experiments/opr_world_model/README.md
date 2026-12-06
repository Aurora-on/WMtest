# 正交端口黎曼世界模型（`OPR-WM`）：代码、推导与多随机种子实验归档

- **完整架构与核心思想推导报告**：[`architecture_and_derivations.md`](architecture_and_derivations.md)（直白讲解整体设计、五大组件的动机、核心公式一步步推导及逐项实验对比）
- **核心模型源码**：[`opr_models.py`](opr_models.py)
- **双精度数学性质单元测试**：[`test_opr_properties.py`](test_opr_properties.py) → [`opr_theorem_verification.json`](opr_theorem_verification.json)
- **第一阶段保守结构消融归档**：[`../structural_hamiltonian/README.md`](../structural_hamiltonian/README.md)

![OPR-WM 多随机种子实测总览](opr_server_overview.svg)

---

## 一、核心实验结论总览（`64×64` 视频输入 · 零物理标签 · 零阻尼标签 · 无解码器）

以下长程 GPU 实验快照采集自 8× NVIDIA L40 集群（同步截止时间 `2026-12-04 10:18` 北京时间）：其中 **`L1`（多档阻尼 20,000 步）与 `L3`（局部关节摩擦 Cart-Pole 15,000 步）已完成全部 3 个独立随机种子 `{0, 1, 2}`**；**`L4`（两阶段像素从头训练 15,000 步）已完成 `mass_spring`、`cart_pole`、`pendulum_multi_v2` 三个完整环境的全部 3 个随机种子（共 9 组）**；**`L2`（纯摩擦正倒放分解 20,000 步）已同步 `seed_0` 完整结果**（及 1,800 步 3 种子结果 `S-D2`）。

### 1.1 `L1`：仅在无阻尼视频上训练 `20,000` 步，零样本盲测六档未知阻尼（3 种子 `mean ± std`）

数据来源：[`server_received/long_runs/l1_dpbench_staged_20k/master_summary.json`](server_received/long_runs/l1_dpbench_staged_20k/master_summary.json) 与 [`server_received/results/matched_20k_32d/summary.json`](server_received/results/matched_20k_32d/summary.json)。

| 模型（`20,000` 步预算，`32D`/`64D` 潜空间） | 无阻尼 `Test-A` (128条)<br>32秒角 MAE / 卡死数 | 单阻尼 $b=0.2$ (128条)<br>32秒角 MAE / 卡死数 | 六档混合 `Test-Multi` (768条)<br>32秒角 MAE / 卡死数 | 长验证集 `Val-Long` (384条)<br>32秒角 MAE / 卡死数 |
|---|---:|---:|---:|---:|
| `LeWM`（官方 64D 基线，单种子） | **0.251** / 0 | 0.648 / 0 | 0.525 / 10 | 0.506 / 4 |
| `LeHami`（官方 32D 基线，单种子） | 0.305 / 0 | 0.636 / 0 | 0.520 / 2 | 0.504 / 1 |
| `Ours-2D`（早期二维耗散模型，见过阻尼训练） | 0.785 / 118 | — | 0.393 / **451** | — |
| `OPR-WM` 保守核（关阻尼对照，3 种子） | 0.4788 ± 0.0301 / **0** | 0.5648 ± 0.0119 / 0 | 0.5111 ± 0.0035 / 0 | 0.5034 ± 0.0054 / 0 |
| **`OPR-WM` 零样本阻尼估计（ZeroShot，3 种子）** | 0.5105 ± 0.0217 / **0.3** | **0.0947 ± 0.0063 (-85.1%) / 0** | **0.1967 ± 0.0139 (-62.2%) / 0.3** | **0.1873 ± 0.0174 (-62.8%) / 0** |
| `OPR-WM` 两标量线性校准（Calibrated，3 种子） | 0.5389 ± 0.0340 / 0.3 | **0.0910 ± 0.0041 (-85.7%) / 0** | 0.1980 ± 0.0164 / 0.3 | 0.1894 ± 0.0216 / 0 |

**六档未知阻尼零标定盲测中位数 $\hat b$（3 种子均值 ± 标准差，整体 `RMSE = 0.0482 ± 0.0066 s⁻¹`）**：

| 真实物理阻尼系数 $b_{\text{真}}$ ($\text{s}^{-1}$) | `0.00` | `0.05` | `0.10` | `0.20` | `0.50` | `1.00` |
|---|---:|---:|---:|---:|---:|---:|
| **3 种子盲测中位数均值 ± 标准差** | **0.0009 ± 0.0013** | **0.0494 ± 0.0028** | **0.0981 ± 0.0027** | **0.1976 ± 0.0047** | **0.4911 ± 0.0109** | **0.9665 ± 0.0218** |
| 三个种子各自中位数 `(s0 / s1 / s2)` | `0.0028 / 0.0000 / 0.0000` | `0.0525 / 0.0500 / 0.0457` | `0.1008 / 0.0993 / 0.0944` | `0.2029 / 0.1985 / 0.1914` | `0.5029 / 0.4938 / 0.4766` | `0.9906 / 0.9711 / 0.9377` |

### 1.2 `L3`：光滑导轨 + 摆轴摩擦视觉 `Cart-Pole`（`15,000` 步 `24D`，3 种子 `mean ± std`）

数据来源：[`server_received/long_runs/l3_anisotropic_cartpole_15k/master_summary.json`](server_received/long_runs/l3_anisotropic_cartpole_15k/master_summary.json)。导轨光滑无摩擦（水平总动量 $p_x$ 精确守恒），仅摆轴存在四档未知摩擦 $b_\theta \in \{0, 0.05, 0.15, 0.35\}$：

| 模型分支（仅输入 `64×64` 视频） | 小车位置 `all_x_mae`<br>（光滑守恒方向） | 水平守恒动量 `px_mae` | 摆角全程误差 `all_phi_mae` | 阻尼末段摆角误差 `damped_late_phi_mae` |
|---|---:|---:|---:|---:|
| `SepH_Conservative`（可分离哈密顿基线） | 0.0349 ± 0.0024 | 0.0370 ± 0.0022 | 0.1664 ± 0.0091 | 0.1521 ± 0.0178 |
| `OPR_Conservative`（仅组件一 + 组件二） | 0.0150 ± 0.0002 (-57.1%) | **0.0252 ± 0.0010 (-31.9%)** | 0.1067 ± 0.0002 | 0.1073 ± 0.0040 |
| `OPR_ScalarPort`（全局标量阻尼） | 0.0159 ± 0.0009 *(误刹恶化↑)* | 0.0280 ± 0.0006 *(守恒变差↑)* | 0.1035 ± 0.0010 | 0.0994 ± 0.0024 |
| **`OPR_CayleyRank1`（组件五，$r=1$）** | **0.0130 ± 0.0011 (-62.9%)** | 0.0266 ± 0.0009 | **0.0777 ± 0.0035** | **0.0133 ± 0.0018 (-91.3%)** |
| **`OPR_CayleyRank2`（组件五，$r=2 > 1$）** | **0.0128 ± 0.0010 (-63.2%)** | 0.0273 ± 0.0009 | **0.0767 ± 0.0032** | **0.0150 ± 0.0013 (-90.1%)** |

### 1.3 `L4` & `S-C1`：五环境长程外推（冻结 100-epoch 检查点 & `15,000` 步像素从头训练 3 种子）

数据来源：[`server_received/long_runs/l4_five_env_100ep/master_summary.json`](server_received/long_runs/l4_five_env_100ep/master_summary.json) 与 [`server_received/results/lehami_five_env/summary_ckpts.json`](server_received/results/lehami_five_env/summary_ckpts.json)。

| 评测设定与环境 | 推演步数 | `LeHami` 基线<br>MAE / 离线偏离倍数 | `OPR_NoDeadzone`<br>MAE / 离线偏离倍数 | `OPR_Deadzone`<br>MAE / 离线偏离倍数 |
|---|---:|---:|---:|---:|
| **L4 像素从头训 15k步 `mass_spring`（3 种子）** | 266步 (`4×`) | 0.3927 ± 0.0223 / 337,095× | **0.2329 ± 0.0245 (-40.7%)** / 6,784× | **0.2348 ± 0.0248 (-40.2%)** / 8,346× |
| **L4 像素从头训 15k步 `cart_pole`（3 种子）** | 150步 (`3.75×`) | 0.4980 ± 0.0057 / 5,195× | **0.3673 ± 0.0030 (-26.2%)** / 40.9× | **0.3715 ± 0.0053 (-25.4%)** / 44.0× |
| **L4 像素从头训 15k步 `pendulum_multi_v2`（3 种子）** | 120步 (`4×`) | **0.6772 ± 0.0248** / 27,789,782× | 0.7762 ± 0.0201 / **2,907,542×** | 0.7830 ± 0.0211 / **3,229,523×** |
| **冻结官方 100ep `pendulum_multi_v2`（3 种子）** | 120步 (`4×`) | 0.9096 ± 0.0641 (end) / 5.71M× | 发散（末段振幅比 **266.2×**） | **0.7388 ± 0.0598 (-18.8% end)** / 19.7k× |
| **冻结官方 100ep `cart_pole` (`a0r`)** | 40步 (`test_K`) | 0.2700 / 2,004× | 0.0752 / 2,616× | **0.0737 (-72.7%)** / 2,869× |
| **冻结官方 100ep `two_body` (`a0v`)** | 266步 (`4×`) | 0.8608 / 12,506× | 0.5542 / 382× | **0.4804 (-44.2%)** / 385× |

### 1.4 `L2`：100% 剔除无阻尼视频的正倒放对称分解（`20,000` 步 `seed_0` 快照 & `1,800` 步 3 种子）

数据来源：[`server_received/long_runs/l2_parity_tier2_20k/puredamped_only_seed_0/summary.json`](server_received/long_runs/l2_parity_tier2_20k/puredamped_only_seed_0/summary.json)、[`unstaged_all6_seed_0/summary.json`](server_received/long_runs/l2_parity_tier2_20k/unstaged_all6_seed_0/summary.json) 与 [`opr_master_summary.json`](opr_master_summary.json)。

- **100% 纯摩擦视频训练（零条 $b=0$ 视频，`20,000` 步 `seed_0`）**：对从未见过的无阻尼 $b=0$ 测试集零标定估出阻尼中位数 **`0.0000 s⁻¹`**（仅 `23/128` 卡死）；`Test-Multi (768)` 32 秒角误差从 `FreeMLP` 的 `0.622 rad` 降至 **`0.3213 rad`**（零标定）与 **`0.2521 rad`**（两参数校准，`-59.5%`）。
- **六档混合单阶段直训（无保守预训练，`20,000` 步 `seed_0`）**：零标定 `Test-Multi` 角误差达 **`0.3157 rad`**（较 `FreeMLP` `0.717 rad` 下降 **`56.0%`**）。

---

## 二、与已有文献的边界说明与客观局限

### 2.1 相关工作归属与本仓库增量边界

- **非欧质量矩阵与端口哈密顿拆分**：在已知状态空间或自编码重构设定下，将能量拆分为位置相关质量 $M(q)$、势能 $V(q)$ 与耗散矩阵 $D(q)$ 并配合对称分裂积分已有先例（如 Zhong & Leonard, *ICRA 2020*；KeyCLD, *ICLR 2021*；PHAST, *ICML 2022*），[LeHami 附录 C.4](https://arxiv.org/html/2610.15267v2) 亦讨论了非等距嵌入下常质量假设的失效；时间反演对称约束可参见 TRS-ODEN (*NeurIPS 2020*)。
- **本工作的具体增量**：面向**无图像解码器、高维过参数化的自监督视觉潜空间**（真实自由度远小于潜维数 $d$），提供：(1) 无需矩阵求逆的连乘方向缩放度规因子；(2) 在校准通道内精确零干预、通道外严格减能的安全死区离线纠偏；(3) 抵消未知潜能量缩放倍数 $c$ 与零点偏移 $c_0$ 的**零样本能量损耗比阻尼估计**；(4) 保护无摩擦守恒方向的低秩局部阻尼更新。

### 2.2 客观局限与适用范围

1. **纯无阻尼单摆 32 秒末端的精度折中**：在 `L1` 无阻尼 `Test-A (128)` 320 步评测上，`OPR_20k_ZeroShot` 的角误差为 `0.5105 ± 0.0217 rad`，高于同预算纯欧氏基线 `LeWM`（`0.251 rad`）与 `LeHami`（`0.305 rad`）——原因是 320 步推演触碰安全管道边界时产生约 `8.5%` 的微小速度折损，以此换取 768 条多档阻尼轨迹不卡死（`0.3/768` vs `Ours-2D` `451/768`）。
2. **安全死区相对无死区纠偏的适用条件**：在冻结高曲率多摆长检查点（`pendulum_multi_v2` `a0m`）与 `two_body` 上，安全死区显著优于无死区纠偏（消除 `266×` 发散或再降 `19.8%` 误差）；而在两阶段从头联合训练的 `L4`（`mass_spring`、`cart_pole`、`pendulum_multi_v2`）中，`OPR_Deadzone` 与 `OPR_NoDeadzone` 的物理误差基本持平（差距 `< 1.5%`），核心收益主要来自位置相关度规与离线纠偏本身对长程振幅爆炸的抑制。
3. **阻尼类型的适用假设**：组件三（能量损耗比）针对全局均匀粘性摩擦给出零样本闭式估计；当系统存在各向异性局部关节摩擦（如光滑导轨阻尼摆杆）时，需通过组件五从含阻尼数据中学习低秩耗散方向 $B$，此时不再是纯保守训练零样本泛化。库仑干摩擦与非光滑碰撞尚未纳入。
4. **评测范围**：当前实验聚焦开环长程物理轨迹预测，尚未包含基于模型预测控制（MPC）的闭环控制评测。

---

## 三、目录结构与复现入口

```text
experiments/opr_world_model/
  README.md                        本说明与多随机种子实验汇总表
  architecture_and_derivations.md  整体架构、核心思想一步步推导与五组件实验报告
  opr_models.py                    OPR-WM 核心实现（度规因子、死区纠偏、能量损耗比、低秩局部阻尼）
  test_opr_properties.py           双精度数学定理单元测试（生成 opr_theorem_verification.json）
  long_opr_backbone.py             64×64 端到端长程训练共用骨干与 float64 多视野评测管线
  long_l1_dpbench_staged_20k.py    L1：20,000 步 32D 多档阻尼盲测训练与评测脚本
  long_l2_parity_tier2_20k.py      L2：20,000 步无预训练 / 纯摩擦正倒放分解训练脚本
  long_l3_anisotropic_cartpole_20k.py  L3：15,000 步局部关节摩擦视觉 Cart-Pole 训练脚本
  long_l4_five_env_100ep.py        L4：15,000 步五环境两阶段端到端像素训练脚本
  submit_long_l1.sh .. l4.sh       Slurm GPU 作业提交入口
  server_*.py / run_opr_server.sbatch  首轮服务器验证脚本（S-D1 / S-D2 / S-D3 / S-C1）
  aggregate_and_plot.py            首轮服务器 JSON 聚合脚本（生成 opr_master_summary.json）
  server_received/
    results/                       首轮 13 组服务器实验 JSON 摘要
    long_runs/                     L1(3/3种子)、L3(3/3种子)、L4(3环境×3种子)、L2(seed_0) 结果 JSON
```

### 本地无数据集快速验证

```bash
# 运行 float64 机器精度定理核验（死区零干预、保辛性、时间反演、局部阻尼守恒核、尺度不变阻尼估计）
python3 experiments/opr_world_model/test_opr_properties.py
```
