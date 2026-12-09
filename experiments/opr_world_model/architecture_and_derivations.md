# 正交端口黎曼世界模型（`OPR-WM`）：双支柱几何架构、核心公式推导与全量三种子实验报告

- 实验索引与机器可读数据入口：[`README.md`](README.md) · 核心模型源码：[`opr_models.py`](opr_models.py) · 双精度数学性质单元测试：[`test_opr_properties.py`](test_opr_properties.py)

> [!IMPORTANT]
> **核心主线**：模型只看 `64×64` 视频帧，**不用任何物理坐标标签、不用阻尼标签、也不用图像解码器**。针对 `G0` 诊断定位的五项底层误差源，我们彻底删除了 `initial_qp`（历史速度修正 MLP）与 `HistoryContextNet`（阻尼上下文黑盒网络），将整体方法收敛为职责正交的**两大紧耦合几何支柱**：**（支柱一）无损过参数化流形几何主干** 与 **（支柱二）尺度及动势能比例双不变的三参数能量账本**。

![OPR-WM 全量 GPU 实测总览](opr_server_overview.svg)

---

## 一、从 `G0` 根因诊断到“双支柱”架构

### 1.1 五项定量根因诊断（`G0`）揭示了什么？

在冻结的 20,000 步视觉编码器上，零重训定量诊断（[`server_diag_g0_seed0.py`](server_diag_g0_seed0.py) $\to$ `g0_seed0_summary.json`）查明了制约长程物理一致性的五条机制：
1. **二阶差分峰值收缩（`D1/D2`）**：`sg2_5pt` 在大摆角摆动上压低峰值速度 `-5.8%`（动能缩水 `11.2%`），使无阻尼窗口潜能量波动 $\operatorname{std}_t[K+V]/\bar K$ 达 `0.2925`；换为四阶中心差分 `fd4_5pt` 即降至 `0.0826`。
2. **动势能比例失配 $\lambda \neq 1$ 污染两参数阻尼估计**：当潜动能与潜势能比例不严格等于 $1:1$（如纯耗散训练检查点实测 $\lambda_{\text{p50}} = 1.290 \pm 0.138$）时，两参数回归中的振荡势能残差会压低强阻尼估计（$b=1 \to 0.809$）并在 $b=0$ 产生假阳性。
3. **黑盒 `initial_qp` 注入初始能量误差（`D3`）**：MLP 速度初始化引入 `16.12%` 初始机械能偏差。
4. **开环法向减能端口偷取切向机械能（`D4`）**：绝对法向速度门控在真实编码上误触发率为 `0.00%`（`B0–B2`），但 320 步开环推演有 `99.9%` 的帧贴管外壁运行，旧版法向阻尼顺带磨掉了 `22%` 切向机械能（`E_rat = 0.78`）。
5. **粗步长不动点残差（`D5`）**：$\Delta t = 1.0, \text{fp}=3$ 的隐式中点残差为 `8.55e-4`，细化至 `n_substeps=2, fp=6` 后降至 `2.41e-5`（改善 `35×`）。

### 1.2 双支柱架构流程图

```mermaid
flowchart TB
    subgraph Pillar2["支柱二：尺度与 K:V 比例双不变的三参数能量账本"]
        Img["历史视频帧 I_(0:T)"] --> Enc["视觉编码器 q_t = E(I_t) in R^d"]
        Enc --> FD4["统一四阶中心差分 fd4_5pt<br/>提取内点速度 v_t 与无黑盒起跑锚点 (M3)"]
        FD4 --> FWL["三参数 FWL 能量账本回归 (M1 / M5-v2)<br/>K_t = c - lambda * V_t - gamma * W_t<br/>+ OLS 标准误显著性门控 gamma > 2.0 * SE"]
    end

    subgraph Pillar1["支柱一：无损过参数化流形几何主干 (能量平坦化 Stage-2: M2)"]
        Metric["零求逆特征伸缩度规 G(q) = L(q)L(q)^T<br/>自动补偿弯曲编码向心力"]
        Pot["保守/受控势能 V(q, u)<br/>由机械能平坦化正则对齐 lambda -> 1"]
        Tube["去噪流形投影器 A(q) 与绝对法向死区<br/>管内干预 === 0"]
    end

    subgraph StepLoop["单步时间对称 Strang 分裂推进 (n_substeps = 2)"]
        direction LR
        S1["1. 白化速度<br/>w = L(q_n)^(-1) v_n"] --> S2["2. 前半步物理耗散<br/>全局衰减 或 无上下文低秩 Cayley (M5)"]
        S2 --> S3["3. 前半步保范法向投影 (M4)<br/>削去法向分量并重标定回 ||w||<br/>严格保证 Delta K_perp === 0"]
        S3 --> S4["4. 隐式对称黎曼辛中心步<br/>6步不动点推进 (q_(n+1), p_(n+1))"]
        S4 --> S5["5. 后半步保范法向投影 (M4)<br/>拉回流形且零动能损耗"]
        S5 --> S6["6. 后半步物理耗散 & 还原<br/>v_(n+1) = L(q_(n+1)) w_1"]
    end

    FD4 --> S1
    FWL -. "零样本物理耗散率 gamma_port >= 0" .-> S2
    FWL -. "零样本物理耗散率 gamma_port >= 0" .-> S6
    Metric --> S1
    Metric --> S4
    Pot --> S4
    Tube --> S3
    Tube --> S4
    Tube --> S5
```

---

## 二、支柱一推导：无损过参数化流形几何主干

### 2.1 零求逆特征伸缩黎曼度规（弯曲流形向心力）

视觉编码曲线 $q = E(x) \in \mathbb{R}^d$ 满足 $\ddot q = E'(x)\ddot x + E''(x)\dot x^2$。可分离哈密顿量 $K(p)+V(q)$ 在平衡点（$\nabla V=0$）高速穿越时加速度恒为零，无法产生向心项 $E''(x^*)\dot x^2$；而强行拉直编码会使差分噪声暴增 `15.2×` 且在圆周拓扑 $S^1$ 上不可行（[`../structural_hamiltonian/diagnose_c3.py`](../structural_hamiltonian/diagnose_c3.py)）。

令非可分离哈密顿量为 $H_{\text{cons}}(q,p,u) = \frac{1}{2}\|L_\phi(q)^\top p\|_2^2 + V_\phi(q,u)$，其中度规平方根构造为 $m$ 个秩-1 单位方向指数伸缩的连乘：

$$
L_\phi(q) = \operatorname{diag}\big(s_\phi(q)\big)\prod_{j=1}^{m}\Big(I_d + \big(e^{\beta_{j,\phi}(q)} - 1\big)\hat u_{j,\phi}(q)\hat u_{j,\phi}(q)^\top\Big), \qquad \|\hat u_{j,\phi}(q)\|_2 = 1.
$$

由于 $(I_d + (e^{\beta_j}-1)\hat u_j\hat u_j^\top)(I_d + (e^{-\beta_j}-1)\hat u_j\hat u_j^\top) = I_d$，只需倒序连乘并将 $\beta_j \mapsto -\beta_j$，即可在 $O(dm)$ 内积内得到精确逆 $L_\phi(q)^{-1}$（双精度误差 `1.4e-16`），并由 $-\frac{1}{2}\nabla_q(p^\top G_\phi(q)p)$ 自动补齐二次型向心力。

### 2.2 保范零耗散管状法向投影（`M4`）与无奇点绝对法向死区

令自监督去噪网络 $A_\psi(q)$ 刻画流形残差 $r_\psi(q) = q - A_\psi(q)$ 及法向算子 $J_r(q) = I_d - DA_\psi(q)$：
1. **绝对法向死区**：仅当 $\|r_\psi(q)\|_2 > \tau_r$ 或绝对法向偏离速度 $\|v_\perp\|_2 = \|J_r(q)v\|_2 > \tau_v$ 时开启平滑门控 $g_{\text{dz}} \in (0, 1)$，管内按位恒等于 `0`，且在摆动最高点 $\|v\| \to 0$ 处绝无除零误触发。
2. **保范零耗散旋转（`M4`）**：管外（$g_{\text{dz}} > 0$）在白化速度 $w = L_\phi(q)^{-1}v$ 上削去法向偏离分量 $g_w = L_\phi(q)^\top J_r(q)^\top v_\perp$ 后，重标定回原速度范数：

$$
\tilde w = w - \beta_\perp g_{\text{dz}}\sigma\, g_w, \qquad w^+ = \frac{\|w\|_2}{\max(\|\tilde w\|_2, \varepsilon)}\,\tilde w \quad\Longrightarrow\quad \Delta K_\perp = \frac{1}{2}\|w^+\|_2^2 - \frac{1}{2}\|w\|_2^2 \equiv 0.
$$

由此既将跑偏速度折回流形切向，又确保 320 步累计法向寄生耗散严格为 **`0.0000`**。

### 2.3 统一四阶中心差分与窗口机械能平坦化（`M2` + `M3`，删除 `initial_qp`）

全程统一采用四阶 5 点中心差分 $v_t^{(4)}$：推理起点直接取历史帧 $t=18$ 的精确四阶中心速度前推 2 步对齐到 $t=20$（`M3`，删除 `initial_qp`，初始能量误差从 `0.1612` 降至 **`0.0204`**）；二阶段在冻结视觉编码器上联合最小化双向推演损失与窗口机械能平坦度损失：

$$
\mathcal{L}_{\text{flat}} = \mathbb{E}\!\left[\frac{\operatorname{Var}_{t}\big(K_\phi(q_t, v_t^{(4)}) + V_\phi(q_t)\big)}{\big(\operatorname{mean}_{t} K_\phi(q_t, v_t^{(4)})\big)^2}\right],
$$

将 3 种子无阻尼窗口能量波动压低 **`8.2×` 至 `0.0357 ± 0.0050`**。

---

## 三、支柱二推导：尺度与动势能比例双不变的三参数能量账本

### 3.1 `M1`：三参数 FWL 回归与 `SE(2.0)` 统计显著性门控

自监督潜动能 $\tilde K_t = c_K K_{\text{真}}(t)$ 与潜势能 $\tilde V_t = c_V V_{\text{真}}(t) + c_0$ 一般具有未知全局尺度 $c_K$、零点 $c_0$ 及未知比例 $\lambda = c_K / c_V > 0$。真实功率平衡律在潜空间严格化为三参数线性方程：

$$
\tilde K_t = c - \lambda \tilde V_t - \gamma \tilde W_t, \qquad \tilde W_t = \int_{t_0}^{t} \|w_\tau\|_2^2\,d\tau.
$$

由 Frisch–Waugh–Lovell 定理，对 $(\tilde K_t, \tilde V_t, \tilde W_t)$ 做时间中心化消去截距 $c$ 与 $c_0$，在 `float64` 下闭式求解 $2\times 2$ 正规方程得出 $(\hat\lambda, \hat\gamma)$ 及其标准误 $\operatorname{SE}(\hat\gamma)$，并施加无量纲统计显著性门控：

$$
\hat\gamma_{\text{port}} = \hat\gamma \cdot \mathbb{I}\big(\hat\gamma > 2.0\,\operatorname{SE}(\hat\gamma)\big).
$$

即便将势能网络人为放大 `5×`，`M1` 还原真实阻尼率的误差仍达机器精度 **`1.1e-13`**。

### 3.2 `M5-v2`（无上下文方向投影低秩 Cayley 端口）与 `M2-Parity`（纯耗散做功补偿平坦化）

- **局部关节摩擦（`M5-v2`，删除 `HistoryContextNet`）**：端口仅参数化纯位置单位方向场 $\hat B_\theta(q) \in \mathbb{R}^{d\times r}$（列范数恒为 `1`）。将投影做功积分 $W_{\hat B}(t) = \int_{t_0}^t \|\hat B_\theta(q_\tau)^\top w_\tau\|_2^2\,d\tau$ 代入同一 `M1` 三参数账本求得局部耗散强度 $\hat\gamma_{\hat B} \ge 0$，令 $B = \sqrt{\hat\gamma_{\hat B}}\hat B_\theta(q)$ 执行秩-$r$ Cayley 中点更新 $w^+ = w - 2\alpha B(I_r + \alpha B^\top B)^{-1}B^\top w$（$\alpha = h/4$），正交子空间 $\ker(\hat B_\theta^\top)$ 100% 原速守恒。
- **纯耗散训练（`M2-Parity`，零条 $b=0$ 视频）**：定义做功补偿机械能 $E_{\text{comp}}(t) = \tilde K_t + \tilde V_t + \operatorname{sg}(\hat\gamma_{\text{M1}})\tilde W_t$。由于 $E_{\text{comp}}(t) = c_K E_0 + c_0 + c_K(\lambda^{-1}-1)V_{\text{真}}(t)$，最小化 $\operatorname{Var}_t[E_{\text{comp}}(t)]/\bar K^2$ 配合前向衰减/反向增能正倒放推演，无需任何一条 $b=0$ 视频即可强迫 $\lambda \to 1.000$。

---

## 四、多随机种子实验验证汇总

1. **`L1` 六档未知阻尼零样本盲测（3 种子 `mean ± std`）**：
   - `Test-A (128, b=0)` 32 秒角 MAE 从 `0.5105 ± 0.0217` 降至 **`0.2311 ± 0.0282 rad`**（能量保持率 `0.978`），全视野 `H=32/80/160/320`（`0.0439 / 0.0719 / 0.1230 / 0.2311`）一致击败 `LeWM_20k`（`0.2508`）与 `LeHami_20k`（`0.3043`）；
   - `Test-Single (b=0.2)` 降至 **`0.0696 ± 0.0039 rad`（`-89.1%`）**，`Test-Multi (768)` 砍半至 **`0.0981 ± 0.0048 rad`（`-81.1%`）**，阻尼盲测 `RMSE = 0.0178 ± 0.0043 s⁻¹`（较 4 种无学习包络基线优 **`17× ~ 60×`**）。
2. **`L3` 光滑导轨局部摩擦 `Cart-Pole`（`M5-v2`，3 种子 `test_48grp` `mean ± std`）**：
   - 删除 `HistoryContextNet` 后，$\hat B_\theta(q)$ 与小车平移方向夹角达 **`88.04° ± 0.17°`**，小车位置误差 **`0.0103 ± 0.0001`**（较标量阻尼 `0.0645` 优 **`6.3×`**），动量保持率 **`98.2% ± 0.3%`**，阻尼末段摆角误差 **`0.0391 ± 0.0095 rad`（`-69.5%`）**。
3. **`L2` 纯耗散零 $b=0$ 视频审计与精炼（完整 3 种子 `mean ± std`）**：
   - 3 种子零重训审计测出 $\lambda_{\text{p50}} = 1.290 \pm 0.138$，仅换 `M1` 即将 $b=1$ 中位数从 `0.809` 提至 **`0.905`**；`M2-Parity` 做功补偿精炼（全部 3 种子完结，仍 0 条 $b=0$ 视频）使 $\lambda_{\text{p50}} \to \mathbf{0.9897 \pm 0.0031}$、`Test-Multi` $b=1 \to \mathbf{1.0097 \pm 0.0003}$（未见 $b=0$ 中位数 `0.0000 ± 0.0000`）、阻尼 `RMSE` 降至 **`0.0733 ± 0.0031 s⁻¹ (-44.3%)`**、未见 `Test-A (b=0)` 误差降低 **`36.9%`**（`0.4433 ± 0.0366 rad, E_rat = 0.937`）、`Test-Single` 降至 **`0.0980 ± 0.0063 rad (-78.0% vs FreeMLP)`**。
4. **`L4` 五环境保守外推（3 种子全 `0` 发散）与 `P3` 多惯量受控单摆在线辨识**：
   - `L4` 在 `mass_spring (-40.2%)`、`cart_pole (-25.4%)`、`pendulum_swingup (-25.8%)`、`two_body (-59.7%)` 全面领先 `LeHami`；
   - `P3` 跨 `8×` 转动惯量（未知 $L, m$）仅凭 `1.7 s`（18 帧）自由摆动在线估出四档未知摩擦 $b \in \{0.0, 0.2, 0.4, 0.6\}$ 的 3 种子中位数 **`0.0000 ± 0.0000`、`0.1768 ± 0.0031`、`0.4016 ± 0.0027`、`0.5420 ± 0.0033` $\text{s}^{-1}$**；在目标门控潜空间闭环 CEM 控制中，`OPR_OnlineM1_MPC` 取得最优含摩擦末段顶角误差 **`1.310 ± 0.079 rad`**（$b=0.4/0.6$ 下较 `OPR_Conservative` 降 **`23.5% / 29.0%`**，较 `LeWM` 降 **`16.6% / 21.0%`**，追回真值摩擦上界 `OPR_OracleB_MPC` **`92.0%`** 增益）。
