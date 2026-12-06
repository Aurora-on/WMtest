# 结构改进保守哈密顿世界模型：原型、机制诊断与正交消融

本目录归档第一阶段针对**无解码器视觉潜空间保守动力学**的原型实现、双精度数学性质核验、编码拉直失效机制诊断、四环境 $2\times 2$ 正交消融、官方 100-epoch 检查点零重训外挂稳定以及椭圆双体轨道反事实实验。在此基础上扩展未知多档阻尼与局部耗散的完整五组件体系见 [`../opr_world_model/README.md`](../opr_world_model/README.md)。

![保守结构消融总览](ablation_overview.svg)

## 核心发现摘要

1. **为什么传统可分离哈密顿模型在弯曲视觉编码上存在原理性偏差？**  
   对视觉编码曲线 $q = E(x)$ 求二阶导得 $\ddot q = E'(x)\ddot x + E''(x)\dot x^2$。在物理平衡点（$\ddot x = 0$）处，静止样本要求势能梯度为零，而高速穿越样本却具有正比于速度平方 $\dot x^2$ 的法向向心加速度，仅靠位置函数 $-\nabla_q V(q)$ 无法同时满足（相关非欧度规坐标效应亦见 [LeHami 附录 C.4](https://arxiv.org/html/2610.15267v2)）。
2. **强行拉直编码轨迹为何走不通（[`diagnose_c3.py`](diagnose_c3.py) → [`c3_diagnosis.json`](c3_diagnosis.json)）？**  
   拓扑上闭合周期摆无法无奇点拉成欧氏直线；数值上强拉直惩罚使编码一步差分信噪比恶化 **15.2 倍**，初始物理读出误差恶化 **1.84 倍**。
3. **位置相关质量矩阵 + 自监督离线纠偏的 $2\times 2$ 正交分工（[`latent_benchmark_results.json`](latent_benchmark_results.json)）**：
   - 在弹簧振子 `mass_spring` 上，位置相关质量矩阵将一步速度平方项误差降低 **53.1%**（`0.501 → 0.235`），离线纠偏将 270 步法向偏离从 **22,070 倍**压至 **28.3 倍**，两者组合将 270 步物理误差降低 **57.1%**（`0.3055 → 0.1310`）。
   - 在椭圆双体引力轨道（[`elliptical_twobody_results.json`](elliptical_twobody_results.json)）上，一步误差中速度平方项占比从 **51.63%** 降至 **27.59%**，动量误差下降 **39.4%**。

## 目录文件与复现入口

- [`models.py`](models.py)：五种同接口预测器（`SeparableHPredictor`、`FreeMLPPredictor`、`RiemannianHPredictor`、`TransverseSepHPredictor`、`RiemTransverseHPredictor`）及零矩阵求逆因子 `WoodburyMetricFactor`、自编码流形投影器 `DenoisingManifoldProjector`。
- [`test_properties.py`](test_properties.py) → [`theorem_verification.json`](theorem_verification.json)：`float64` 机器精度核验（保辛二形式误差 `7.77e-16`、时间反演误差 `4.44e-16`、黎曼测度恒等式误差 `2.34e-15`、强扰动单步耗散 $\Delta H_{\text{tot}} \le 0$，以及 $S^1$ 圆周变速运动基准 `0.1561 → 0.0065`）。
- [`diagnose_c3.py`](diagnose_c3.py) → [`c3_diagnosis.json`](c3_diagnosis.json)：编码拉直干预恶化长程预测的原因拆解。
- [`run_latent_benchmark.py`](run_latent_benchmark.py) → [`latent_benchmark_results.json`](latent_benchmark_results.json)：四个官方冻结视觉编码环境上的 5 模型正交消融评测。
- [`run_e2e_pixel_experiment.py`](run_e2e_pixel_experiment.py) → [`e2e_pixel_results.json`](e2e_pixel_results.json)：单阶段端到端像素训练对照（验证移动流形滞后现象）。
- [`run_official_ckpt_and_twostage_e2e.py`](run_official_ckpt_and_twostage_e2e.py) → [`plugplay_and_twostage_results.json`](plugplay_and_twostage_results.json)：官方 100-epoch 检查点零重训外挂稳定与两阶段端到端像素训练。
- [`run_elliptical_twobody.py`](run_elliptical_twobody.py) → [`elliptical_twobody_results.json`](elliptical_twobody_results.json)：双体圆轨道 vs 椭圆轨道反事实机制验证。
- [`make_summary_assets.py`](make_summary_assets.py) → [`ablation_overview.svg`](ablation_overview.svg)：汇总对比图生成脚本。

## 快速运行验证

在配置好 PyTorch 的 Python 环境中，可在仓库根目录直接运行双精度定理与数值性质核验（无需外部数据集）：

```bash
python3 experiments/structural_hamiltonian/test_properties.py
```
