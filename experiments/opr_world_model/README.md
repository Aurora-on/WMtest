# 正交端口黎曼世界模型（`OPR-WM`）：双支柱几何架构、推导与多随机种子实验归档

- **双支柱架构与核心公式推导主报告**：[`architecture_and_derivations.md`](architecture_and_derivations.md)（直白讲解从 `G0` 五项根因诊断到“双支柱”极简架构的完整推理链、公式推导与逐项消融）
- **未知摩擦在线辨识与闭环控制方案**：[`latent_mpc_plan.md`](latent_mpc_plan.md) · [`server_exp_p3_latent_mpc.py`](server_exp_p3_latent_mpc.py)
- **核心模型与双精度数学定理核验**：[`opr_models.py`](opr_models.py) · [`test_opr_properties.py`](test_opr_properties.py) $\to$ [`opr_theorem_verification.json`](opr_theorem_verification.json)
- **第一阶段保守结构消融归档**：[`../structural_hamiltonian/README.md`](../structural_hamiltonian/README.md)

![OPR-WM 多随机种子实测总览](opr_server_overview.svg)

---

## 一、方法主线：两大紧耦合几何支柱（零物理标签 · 零阻尼标签 · 无图像解码器 · 零黑盒经验修正网）

经过 `G0` 零重训定量诊断（[`server_diag_g0_seed0.py`](server_diag_g0_seed0.py)），我们将早期“五组件堆叠”彻底精简收敛为**两大紧耦合几何支柱**，**删除了 `initial_qp`（历史速度修正 MLP）与 `HistoryContextNet`（阻尼上下文黑盒网络）**：

1. **支柱一：无损过参数化流形几何主干（Lossless Over-Parameterized Manifold Backbone）**
   - **零求逆特征伸缩黎曼度规** $G_\phi(q) = L_\phi(q)L_\phi(q)^\top$：以 $O(dm)$ 倒序符号翻转给出机器精度闭式逆（`1.4e-16`），自动产生弯曲视觉流形上的速度平方克氏符向心力；
   - **保范零耗散管状法向投影（`M4`）+ 无奇点绝对 $v_\perp$ 死区**：开环推演越出管壁时在白化速度空间削去法向分量并重标定回原动能球面（$\Delta K_\perp \equiv 0$），使 320 步累计法向寄生耗散严格归零（`0.0000`），将 32 秒无阻尼能量保持率从 `0.78` 提升至 **`0.978`**；
   - **统一四阶中心差分（`fd4_5pt`）与窗口机械能平坦化（`M2` + `M3`）**：消除 `sg2` 的 `-5.8%` 峰值速度收缩与 `initial_qp` 的 `16.1%` 初始能量误差，将无阻尼窗口能量波动压低 **`8.2×` 至 `0.0357 ± 0.0050`**。
2. **支柱二：尺度与动势能比例双不变的三参数能量账本（Scale- & K:V-Invariant 3-Parameter Energy Ledger）**
   - **三参数 FWL 能量账本 + `SE(2.0)` 统计显著性门控（`M1`）**：在 `float64` 下闭式求解时间中心化回归 $\tilde K_t = c - \lambda \tilde V_t - \gamma \tilde W_t$，同时对未知全局尺度 $c_K$、零点偏移 $c_0$ 与**任意动势能比例失配 $\lambda = c_K / c_V$**（`5×` 缩放误差 `1.1e-13`）严格不变；
   - **无上下文切向投影低秩 Cayley 端口（`M5-v2`）与纯耗散做功补偿平坦化（`M2-Parity`）**：用同一三参数账本结合纯位置单位方向场 $\hat B_\theta(q)$ 的投影做功积分 $W_{\hat B}(t)$ 直接驱动各向异性耗散（无需 `HistoryContextNet`），并在 100% 纯阻尼（零条 $b=0$ 视频）训练中通过 $\operatorname{Var}_t[K+V+\operatorname{sg}(\hat\gamma)W]/\bar K^2$ 自发对齐 $\lambda \to 1.000$。

---

## 二、核心多随机种子实验结果总览（全部 3 独立随机种子 `{0, 1, 2}` `mean ± std`）

### 2.1 `L1`：仅在 `b=0` 视频训练 `20,000` 步，零样本盲测六档未知阻尼（3 种子 `mean ± std`）

数据来源：[`server_received/results/exp_m34_seed0/summary_l1_m1234_3seed_master.json`](server_received/results/exp_m34_seed0/summary_l1_m1234_3seed_master.json) 与 [`server_received/results/matched_20k_32d/summary.json`](server_received/results/matched_20k_32d/summary.json)。

| 模型（`20,000` 步预算，`32D`/`64D` 潜空间） | 无阻尼 `Test-A` (128条)<br>32秒角 MAE / 卡死数 | 单阻尼 $b=0.2$ (128条)<br>32秒角 MAE / 卡死数 | 六档混合 `Test-Multi` (768条)<br>32秒角 MAE / 卡死数 | 长验证集 `Val-Long` (384条)<br>32秒角 MAE / 阻尼 `RMSE` |
|---|---:|---:|---:|---:|
| `LeWM_20k`（官方 64D 基线） | 0.2508 / 0 | 0.6480 / 0 | 0.5250 / 10 | 0.5060 / — |
| `LeHami_20k`（官方 32D 基线） | 0.3043 / 0 | 0.6361 / 0 | 0.5195 / 2 | 0.5040 / — |
| `Ours-2D`（早期二维耗散模型，见过阻尼训练） | 0.7850 / 118 | — | 0.3930 / **451** | — |
| 旧版 `OPR-WM`（五组件版，3 种子） | 0.5105 ± 0.0217 / 0.3 | 0.0947 ± 0.0063 / 0.0 | 0.1967 ± 0.0139 / 0.3 | 0.1873 ± 0.0174 / 0.0482 |
| `OPR-WM` 保守核（`M2–M4`, 关 `M1`, 3 种子） | **0.2307 ± 0.0278** / 2.0 | 0.6309 ± 0.0064 / 0.0 | 0.5160 ± 0.0018 / 2.0 | 0.5023 ± 0.0029 / — |
| **双支柱 `OPR-WM`（`M1–M4`, 零标定, 3 种子）** | **0.2311 ± 0.0282 / 2.0** | **0.0696 ± 0.0039 (-89.1%) / 0.0** | **0.0981 ± 0.0048 (-81.1%) / 2.0** | **0.0908 ± 0.0044 / 0.0178 ± 0.0043** |

- **无阻尼 `Test-A` 全视野（`H = 32 / 80 / 160 / 320`）全面领先**：双支柱 `OPR-WM` 依次为 **`0.0439 ± 0.0007` / `0.0719 ± 0.0027` / `0.1230 ± 0.0080` / `0.2311 ± 0.0282 rad`**，在每一个视野上均同时击败 `LeWM_20k`（`0.0725 / 0.1128 / 0.1636 / 0.2508`）与 `LeHami_20k`（`0.1142 / 0.1507 / 0.2144 / 0.3043`）。

**六档未知阻尼零标定盲测中位数 $\hat b$（3 种子 `mean ± std`，`Val-Long` `RMSE = 0.0165 ± 0.0037 s⁻¹`，`Test-Multi` `RMSE = 0.0178 ± 0.0043 s⁻¹`）**：

| 真实物理阻尼系数 $b_{\text{真}}$ ($\text{s}^{-1}$) | `0.00` | `0.05` | `0.10` | `0.20` | `0.50` | `1.00` |
|---|---:|---:|---:|---:|---:|---:|
| **双支柱 `M1+SE(2.0)` 3 种子中位数** | **0.0000 ± 0.0000** | **0.0487 ± 0.0006** | **0.0972 ± 0.0006** | **0.1959 ± 0.0007** | **0.4907 ± 0.0021** | **0.9753 ± 0.0035** |
| 三个种子各自中位数 `(s0 / s1 / s2)` | `0.0000 / 0.0000 / 0.0000` | `0.0495 / 0.0488 / 0.0479` | `0.0975 / 0.0977 / 0.0964` | `0.1966 / 0.1963 / 0.1949` | `0.4930 / 0.4912 / 0.4879` | `0.9802 / 0.9728 / 0.9730` |

### 2.2 `L3`：光滑导轨 + 摆轴摩擦视觉 `Cart-Pole`（`M5-v2` 无上下文网络，3 种子 `test_48grp` `mean ± std`）

数据来源：[`server_received/results/exp_m5_l3_seed0/summary_m5_v2_3seed_master.json`](server_received/results/exp_m5_l3_seed0/summary_m5_v2_3seed_master.json)。导轨完全光滑（水平总动量 $p_x$ 守恒），仅摆轴含未知四档摩擦 $b_\theta \in \{0, 0.05, 0.15, 0.35\}$，**彻底删除 `HistoryContextNet`**：

| 模型分支（仅输入 `64×64` 视频，零上下文网络） | 小车位置 `all_x_mae` ↓<br>（光滑守恒方向） | 阻尼工况小车动量保持率<br>`px_ret` ↑ | 无摩擦 $b_\theta=0$ 摆角<br>`b0_phi_mae` ↓ | 阻尼末段摆角误差<br>`damped_late_phi` ↓ | 全程摆角误差<br>`all_phi_mae` ↓ |
|---|---:|---:|---:|---:|---:|
| `OPR_Conservative`（纯保守黎曼核） | 0.0138 ± 0.0004 | **0.997 ± 0.005** | **0.0934 ± 0.0036** | 0.1283 ± 0.0030 | 0.1218 ± 0.0010 |
| `OPR_Scalar_M1_SE`（全局各向同性标量阻尼） | 0.0645 ± 0.0001 *(恶化 4.7×)* | 0.805 ± 0.015 *(误刹)* | 0.1092 ± 0.0057 | 0.0440 ± 0.0053 | 0.0744 ± 0.0046 |
| **`OPR_M5_CayleyR1_OLS3`（无门控投影账本，$r=1$）** | **0.0101 ± 0.0000** | **0.982 ± 0.003** | 0.1184 ± 0.0028 | **0.0309 ± 0.0098 (-75.9%)** | **0.0723 ± 0.0050 (-40.6%)** |
| **`OPR_M5_CayleyR1_SE20`（`SE(2.0)` 投影账本，$r=1$）** | **0.0103 ± 0.0001 (优 6.3×)** | **0.982 ± 0.003** | **0.1088 ± 0.0057** | **0.0391 ± 0.0095 (-69.5%)** | **0.0745 ± 0.0041 (-38.8%)** |

- 3 个随机种子学到的白化耗散单位方向 $\hat B_\theta(q)$ 与光滑小车平移方向 $e_x$ 的夹角中位数达 **`88.04° ± 0.17°`**。

### 2.3 `L2`：100% 剔除无阻尼视频（零条 $b=0$ 视频）的三参数账本审计与做功补偿正倒放精炼

数据来源：[`server_received/results/exp_l2_m134_verify/summary_l2_m134_3seed.json`](server_received/results/exp_l2_m134_verify/summary_l2_m134_3seed.json) 与 [`server_received/long_runs/l2_parity_tier2_20k/master_summary.json`](server_received/long_runs/l2_parity_tier2_20k/master_summary.json)。

- **三随机种子零重训比例失配审计**：直接测出 `puredamped_only` 检查点的动势能比例 $\lambda_{\text{p50}} = 1.2897 \pm 0.1376$（`unstaged_all6` 为 `1.2981 ± 0.0697`）；零重训切换 `M1` 即将验证集 $b=1$ 盲测中位数从 `0.8086 ± 0.0643` 提升至 **`0.9050 ± 0.0281`**（`unstaged_all6` 升至 **`0.9127 ± 0.0638`**），未见 `Test-A (b=0)` 末段能量保持率从 `0.771` 提升至 **`0.926`**。
- **冻结编码器做功补偿正倒放精炼（`M2-Parity`，严格 0 条 $b=0$ 视频，完整 3 种子 `mean ± std`，[`summary_l2_puredamped_only_m2parity_3seed.json`](server_received/results/exp_l2_m134_verify/summary_l2_puredamped_only_m2parity_3seed.json)）**：在 `puredamped_only` 上最小化 $\operatorname{Var}_t[K+V+\operatorname{sg}(\hat\gamma_{\text{M1}})W]/\bar K^2$ 后，3 种子 $\lambda_{\text{p50}}$ 收敛至 **`0.9897 ± 0.0031`**，`Test-Multi` $b=1$ 中位数达 **`1.0097 ± 0.0003`**（未见 $b=0$ 中位数 `0.0000 ± 0.0000`，验证集误报率仅 `0.5% ± 0.7%`），阻尼 `RMSE` 降至 **`0.0733 ± 0.0031 s⁻¹ (-44.3%)`**，未见无阻尼 `Test-A (b=0)` 误差降至 **`0.4433 ± 0.0366 rad (-36.9%, E_rat = 0.937 ± 0.017)`**，`Test-Single` 降至 **`0.0980 ± 0.0063 rad (-78.0% vs FreeMLP)`**，`Test-Multi` 降至 **`0.2367 ± 0.0271 rad`**（卡死减 `60%`）。

### 2.4 `L4` 五环境保守长程外推（3 种子全齐）与 `P1` / `P3` 多惯量在线摩擦辨识

- **`L4` 五环境 `15,000` 步像素端到端训练（5 环境 × 3 种子，全部 `0` 发散，[`l4_five_env_100ep/master_summary.json`](server_received/long_runs/l4_five_env_100ep/master_summary.json)）**：较 `LeHami` 在 `mass_spring`（`0.2348 vs 0.3927`, `-40.2%`）、`cart_pole`（`0.3715 vs 0.4980`, `-25.4%`）、`pendulum_swingup`（`0.4308 vs 0.5809`, `-25.8%`）、`two_body_dm_dt02`（`0.1842 vs 0.4569`, `-59.7%`）全面大幅降低误差并消除长程振幅爆炸。
- **`P1` 无学习信号处理阻尼基线与窗口帧长消融（3 种子，[`p1_diagnostics/summary.json`](server_received/results/p1_diagnostics/summary.json)）**：4 种无学习包络/衰减法在三种潜空间上的阻尼 `RMSE` 为 `0.3035 ~ 1.0751 s⁻¹`，比双支柱 `M1`（`0.0178 s⁻¹`）差 **`17× ~ 60×`**；仅看 `4–5` 帧历史时 `OPR-WM` 32 秒误差已比看满 21 帧的 `LeWM`/`LeHami` 低 `31%–35%`。
- **`P3` 多惯量受控单摆（`pendulum_swingup`）跨 `8×` 转动惯量的在线零样本摩擦辨识 + 潜空间闭环 MPC（完整 3 种子 `mean ± std`，[`summary_p3_latent_mpc_3seed_master.json`](server_received/results/exp_p3_latent_mpc/summary_p3_latent_mpc_3seed_master.json)）**：模型 100% 仅在 $b=0$ 随机力矩视频上训练（摆长 $L \in \{0.7, 1.0, 1.4\}\,\text{m}$、质量 $m \in \{0.5, 1.0, 2.0\}\,\text{kg}$ 仅由图像像素隐式呈现）；仅凭开头 18 帧（`1.7 s`）自由摆动，在线 `M1+SE(2.0)` 对 $b \in \{0.0, 0.2, 0.4, 0.6\}\,\text{s}^{-1}$ 的 3 种子盲测中位数达 **`0.0000 ± 0.0000`、`0.1768 ± 0.0031`、`0.4016 ± 0.0027`、`0.5420 ± 0.0033` $\text{s}^{-1}$**；在目标门控闭环 CEM 控制中，`OPR_OnlineM1_MPC` 取得全部学习模型最优的全工况（**`1.329 ± 0.077 rad`**）与含摩擦工况（**`1.310 ± 0.079 rad`**）末段顶角误差，在 $b=0.4 / 0.6$ 下较 `OPR_Conservative_MPC`（`1.675 / 1.844`）降低 **`23.5% / 29.0%`**、较 `E2E_LeWM_MPC`（`1.536 / 1.658`）降低 **`16.6% / 21.0%`**，零标签追回真值摩擦上界 `OPR_OracleB_MPC`（`1.279 ± 0.090`）**`92.0%`** 的增益。

---

## 三、文献边界与客观局限

1. **相关工作归属与本仓库增量边界**：已知状态或自编码器下的黎曼质量与端口哈密顿拆分见 Zhong & Leonard (*ICRA 2020*)、KeyCLD (*ICLR 2021*)、PHAST (*ICML 2022*) 及 [LeHami 附录 C.4](https://arxiv.org/html/2610.15267v2)，时间反演神经 ODE 见 TRS-ODEN (*NeurIPS 2020*)。本工作的增量聚焦**无图像解码器的高维过参数化视觉潜空间**：(1) 保范零耗散管状法向投影（`M4`）配合零求逆特征伸缩度规与四阶能量平坦化（`M2/M3`），彻底解决法向纠偏偷取切向机械能难题；(2) 同时对全局尺度、零点偏移与动势能比例失配（$\lambda \neq 1$）不变的三参数 FWL 能量账本（`M1`）及其无上下文方向投影（`M5-v2`）与做功补偿平坦化（`M2-Parity`）。
2. **客观局限**：(1) 局部关节摩擦（`L3`）虽已无需阻尼标签或 `HistoryContextNet`，但仍需从含阻尼混合轨迹中学习受阻子空间方向场 $\hat B_\theta(q)$；(2) 库仑干摩擦与非光滑碰撞跳变尚待扩展。

---

## 四、本地无数据集快速核验

```bash
# 运行 float64 机器精度定理核验（含保范法向投影零耗散、5倍动势能比例失配下的 M1 不变性、保辛性、低秩 Cayley 正交守恒核）
python3 experiments/opr_world_model/test_opr_properties.py
```
