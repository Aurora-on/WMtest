# 正交端口黎曼世界模型（`OPR-WM`）：构造说明、数学核对与边界

- 实验结果与数据索引：[`README.md`](README.md) · 核心源码：[`opr_models.py`](opr_models.py) · 性质单测：[`test_opr_properties.py`](test_opr_properties.py)

> [!NOTE]
> 本文档已按 `OPR-WM阶段汇总_修正版_2026-12-09.md` 第 4、5 节修订，严格区分**已实测结论**、**按构造恒成立的代数性质**与**代码/数据不符而撤回的旧表述**。

---

## 一、核心构造与诊断依据

### 1.1 `G0` 零重训诊断实测（L1 种子 0，[`g0_seed0_summary.json`](server_received/results/diag_g0_seed0/g0_seed0_summary.json)）

1. **速度口径差异**：无阻尼 21 帧窗口能量波动 $\operatorname{std}_t[K+V]/\bar K$ 中位数，5 点二次平滑 `sg2_5pt` 为 `0.2925`，2 阶中心差分 `cd2_3pt` 降至 `0.0933`（贡献绝大部分降幅），5 点 4 阶中心差分 `fd4_5pt` 再微降至 `0.0826`。
2. **初始能量误差**：黑盒 `initial_qp` 起点在 `Val-Long b=0` 上相对平均动能的中位数误差为 **`8.1%`**；零重训换用第 18 帧中心起点后为 `6.7–7.5%`；经 M2 重训并叠加起点 `K_fit` 动能缩放后降至 **`2.0%`**。
3. **横向端口开环行为**：新绝对法向速度门控在真实编码低能段（`B0–B2`）触发率为 `0.00%`，但在 320 步开环推演中 **99.9% 的帧触发**（`Z2` 实测位置门触发 `99.9%`，速度门 `19.0%`，`‖r‖/tau_r` 中位数 `2.78`），故旧版耗散横向步在推演期持续泄漏能量。
4. **不动点残差**：$\Delta t = 1.0, \text{fp}=3$ 的相对残差中位数为 `3.8e-4`（`q_rel p99 = 4.0e-2`），细化至 $\Delta t = 0.5, \text{fp}=6$ 后中位数降至 `4.3e-9`（`p99 ≈ 1e-5`）。

---

## 二、数学构造与严格核对

### 2.1 弯曲编码运动学恒等式与黎曼度规

- **成立的运动学恒等式**：视觉编码曲线 $q = E(x) \in \mathbb{R}^d$ 满足 $\ddot q = E'(x)\ddot x + E''(x)\dot x^2$；可分离哈密顿量 $K(p)+V(q)$ 在平衡点（$\nabla V=0$）无法给出速度平方的法向项 $E''(x)\dot x^2$。
- **度规构造（按构造成立）**：$H_{\text{cons}}(q,p,u) = \frac{1}{2}\|L_\phi(q)^\top p\|_2^2 + V_\phi(q,u)$，其中
  $$L_\phi(q) = \operatorname{diag}\big(s_\phi(q)\big)\prod_{j=1}^{m}\Big(I_d + \big(e^{\beta_{j,\phi}(q)} - 1\big)\hat u_{j,\phi}(q)\hat u_{j,\phi}(q)^\top\Big), \quad |\beta_j| \le 0.22.$$
  倒序取 $\beta_j \mapsto -\beta_j$ 给出闭式逆 $L_\phi(q)^{-1}$。
- **如实边界与从头无度规对照（2026-12-10，`Item 0` & `Item 2`）**：在旧检查点上仅在推理账本中把度规换成欧氏度规影响很小（`0.044 vs 0.048`），但当从头关闭度规训练一阶段 `20,000` 步 + 二阶段 `800` 步（`metric_enabled=False`，[`summary_item2_nometric_wjac0003_seed0.json`](server_received/results/exp_item0_3_seed0/summary_item2_nometric_wjac0003_seed0.json)）时，一步正则动量相对误差中位数从 `0.0348` 升至 `0.0973`，`Val-Long` `b=0` 32s 误差从 `0.2063` 升至 **`0.6722`**，阻尼 `b_RMSE` 从 `0.0162` 升至 `0.0514`。另一方面，`Item 0` 离面测量（[`summary_item0_offsurface_seed0.json`](server_received/results/exp_item0_3_seed0/summary_item0_offsurface_seed0.json)）表明度规动能项 $\partial^2 K/\partial q^2$ 在数据曲面外法向存在 `10–15` 个负特征值（关闭横向步时 10 步线性化随机法向增益为 `5.833`，开启速度切向投影后降至 `0.685`），即度规降低一步动力学与能量拟合误差的同时依赖横向速度稳定来抑制离面发散。

### 2.2 横向速度稳定（`conserve_e` 与 `jacobian_proj`）及位置投影否定（`Item 3`）

- **两套保范横向速度路径**：令去噪投影器 $A_\psi(q)$ 给出残差 $r_\psi(q) = q - A_\psi(q)$ 与法向算子 $J_r(q) = I_d - DA_\psi(q)$。每个子步前后对速度执行以下二者之一并缩回白化速度原模长 $\|w\|_2$（能量耗散按构造恒为 `0`）：
  1. **门控小步转向（`conserve_e`）**：$\tilde w = w - \beta_\perp g_{\text{dz}}\sigma\, g_w,\ w^+ = \frac{\|w\|_2}{\max(\|\tilde w\|_2, \varepsilon)}\,\tilde w$（开环推演中 `98–100%` 步触发，`Z2` 实测每半步中位转角 `0.15°`）。
  2. **无门控直接雅可比切向投影（`jacobian_proj`）**：$v_{\tan} = DA_\psi(q)v,\ \tilde w = L_\phi(q)^{-1}v_{\tan},\ w^+ = \frac{\|w\|_2}{\max(\|\tilde w\|_2, \varepsilon)}\,\tilde w$（无 `deadzone_gate`、无 `beta_perp` 超参，两次 vs 一次速度差 `0.0027 / 0.0045`）。
- **核对说明与 2026-12-10 对照结论**：
  - `test_opr_properties.py` 的保辛与可逆测试仅在关闭横向投影或管内（$g_{\text{dz}}=0$）、无阻尼、$h=0.05$、14 次迭代下成立；实际推演中横向速度修正每半步均生效，系统整体不是严格辛映射。
  - **投影器有效秩与长时域 3 种子对照（`H=[24,44,76]`）**：雅可比 Frobenius 惩罚 `w_jac = 0.003` 可在共用代码与瓶颈维数下将 `L1` 投影器有效秩压至 `1.0`、`L3` 压至 `2.0`。但在 1 自由度弯曲曲线 `L1` 上，将有效秩从 `3.0`（`w_jac=0`）压到 `1.0`（`w_jac=0.003`）引入高频切向相位滑移（`seed=0` `Val-Long b=0` 从 `0.1923` 升至 `0.2169`）。在 `w_jac=0, H=[24,44,76]` 下，3 个种子实测显示无门控 `jacobian_proj` 与门控 `conserve_e` 均值精度持平（`Val-Long b=0` 均值: `0.1638` vs `0.1660`；锁定终测 `Test-A` 均值: `0.1710` [`0.200/0.153/0.160`] vs `0.1821` [`0.182/0.192/0.172`]，`Test-Multi` 均值: `0.0860` vs `0.0878`），且 `jacobian_proj` 在全部验证与测试子集上实现 `0 / 0 / 0` 停滞与更低的末段相位对齐误差（`Val-Long` `0.0868` vs `0.1014`），但跨种子跨度较大。
  - **位置硬投影否定（`Item 3`）与滤切向速度级 Baumgarte 补救（`2026-12-11`，`seed=0 Val-Long`）**：直接投影位置 $q_1 \leftarrow A(q_1)$（含 16-NN 局部 PCA 替代及训练环重训）因残差切向分量直接篡改相位，使 `Val-Long b=0` 退化至 `0.3434–0.6773`；而纯速度切向投影 $\dot r_\perp \approx 0$ 无法消除已累积法向偏移（推演中仅 `8.4%` 步留在 $\tau_r$ 内）。改用雅可比滤除切向后的纯法向残差 $r_\perp(q)=(I-DA(q))(q-A(q))$ 在速度空间做无死区弧长比例向内微倾（[`server_exp_drift_remedies_seed0.py`](server_exp_drift_remedies_seed0.py)），零重训即可将管内占比提至 `85.8%`、`b=0` 降至 `0.1427`，与可学习连续松弛率联合二阶段训练后在 `seed=0 Val-Long` 上达 `0.1245`（无起点缩放 `0.1862`，停滞 `0`），触及起点 `~1.8%` 能量偏差在真实非线性单摆上造成的周期漂移下界（`0.116–0.129 rad`，[`start_energy_floor.json`](server_received/results/exp_drift_remedies_seed0/start_energy_floor.json)）。

### 2.3 速度统一、起点动能缩放与能量平坦化（`M2` / `M3`）

- 训练目标、起点与账本统一采用 5 点 4 阶中心差分近似（`fd4_5pt`，四阶近似而非精确导数）。
- 推理从第 18 帧出发，取中心速度并**按账本拟合线给出的该帧动能重缩放初始速度模长（限幅 `0.5–1.5×`）**，前滚 2 帧对齐至第 20 帧；`initial_qp` 参数保留在检查点内但推理时不调用。
- 二阶段损失加入无阻尼窗口能量平坦项：
  $$\mathcal{L}_{\text{flat}} = \mathbb{E}\!\left[\frac{\operatorname{Var}_{t}\big(K_\phi(q_t, v_t^{(4)}) + V_\phi(q_t)\big)}{\big(\operatorname{mean}_{t} K_\phi(q_t, v_t^{(4)})\big)^2}\right].$$

### 2.4 三参数能量账本与门控（`M1` / `M2-Parity` / `M5`）

- **能量账本恒等式**：若潜能量与真实能量满足严格线性关系 $\tilde K_t = c_K K(t),\ \tilde V_t = c_V V(t) + c_0$，则功率平衡对应三参数回归
  $$\tilde K_t = c - \lambda \tilde V_t - \gamma \tilde W_t, \qquad \tilde W_t = \int_{t_0}^{t} \|w_\tau\|_2^2\,d\tau.$$
  对全局尺度、零点与比例 $\lambda$ 的不变性由回归自由参数按构造吸收（对观测噪声**不**不变）。
- **与数据的偏差**：实测重训后 $\lambda$ 随能量段变化约 `4%`（`1.00 / 1.04 / 1.04 / 1.005`），说明潜能量并非真实能量的严格线性函数，且阻尼估计跨档存在约 `2–2.7%` 比例偏低。
- **门控说明**：$\hat\gamma_{\text{port}} = \hat\gamma \cdot \mathbb{I}(\hat\gamma > z \cdot \operatorname{SE}(\hat\gamma))$ 中，$\operatorname{SE}$ 基于独立残差假设，17 个相邻帧并不满足独立性，因此 $z=2.0$（或 L2 的 $z=1.0$）本质上是一个无量纲经验阈值。
- **方向耗散与做功补偿（含 2026-12-10 `L3 M5-v3` 法向泄漏修复）**：低秩 Cayley 步的有限步能量恒等式及 $\ker(B^\top)$ 不变性按构造成立；`M2-Parity` 的做功补偿平坦损失 $\operatorname{Var}_t[\tilde K_t + \tilde V_t + \operatorname{sg}(\hat\gamma)\tilde W_t]/\bar K^2$ 在代数上等价于惩罚拟合比例 $\lambda$ 偏离 `1`。在 2 自由度小车摆 `L3` 上，由于白化速度空间中小车切向 $e_x$ 与摆杆切向 $e_\theta$ 存在惯性耦合夹角（约 `23°`），任何满足“不刹小车”（$\hat B^\top e_x = 0$）且严格位于 2D 物理切平面 $\operatorname{span}(e_x, e_\theta)$ 内的摆轴耗散余向量方向必须对齐正交补对偶基 $e_\theta^\perp = e_\theta - \operatorname{proj}_{e_x}(e_\theta)$（从而与 $e_\theta$ 呈约 `67°` 余角）。`M5-v3` 在不改瓶颈维数（`12`）且不给定流形维数的前提下，用 `w_jac=0.003` 拟合有效秩自动收敛至 `2.0` 的切向滤波器，对原始方向施加 3 次迭代雅可比滤波 $v_B \leftarrow DA_{\tan}(q)^3 L_\phi(q) B_{\text{raw}}(q)$ 并附加原始法向能量比自监督损失（去掉训练期 `.clamp(0.0, 12.0)` 上限），将 3 个种子的 $\hat B(q)$ 距 2D 切平面夹角从 `65.8°/45.7°/63.8°` 压至 `6.4°/5.4°/6.6°`、距 $e_\theta^\perp$ 夹角压至 `8.2°/6.4°/7.5°`，恢复了四档摩擦下的严格单调性与跨种子尺度一致性。
