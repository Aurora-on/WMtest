# WMtest：耗散视觉动力学实验

整理二维耗散模型与 **LeHami、LeWM、H-JEPA** 的训练代码、配置、验证结果及演示。保留官方核心代码的来源与许可证；原始实验文件按目录归档，新增文档提供阅读和运行入口。

## 最新研究结论

1. **正交端口黎曼世界模型（`OPR-WM`，2026-12）**：针对高维无解码器视觉潜空间，提出按物理职责正交拆分保守度规、安全死区离线纠偏与耗散端口的世界模型。在 L40 GPU 三独立随机种子评测中：
   - **零样本六档阻尼盲测（`L1` & `P1`，仅无阻尼视频训练 20,000 步）**：768 条 32 秒测试轨迹角度 MAE 达 **`0.1967 ± 0.0139 rad`**（较 `LeWM` `0.525` / `LeHami` `0.520` 降低 **62%**，仅给 `4–5` 帧时亦降低 **31%–35%**），六档未知阻尼零标定盲测 `RMSE = 0.0482 ± 0.0066 s⁻¹`（优于 4 类无学习包络/衰减基线 **6.3×–20×**）；无阻尼 `Test-A` 在前 `80` 步内优于 `LeHami`（`H=32` 降低 **46.9%**），`320` 步（16 周期）末端因 2 步不动点相位微漂升至 `0.5105 rad`。
   - **纯摩擦正倒放分解（`L2`）与五环境长程外推（`L4`，各 3 种子）**：100% 剔除 $b=0$ 视频训练后对未见无阻尼盲测中位数全为 `0.0000 s⁻¹`；五环境像素从头训练全部消除 `4.8×–54.6×` 末段振幅爆炸（`4/5` 环境误差显著下降）。
   - **局部关节摩擦 `Cart-Pole`（`L3`，15,000 步 3 种子）**：低秩局部阻尼将阻尼末段摆角误差降低 **91.3%**（`0.1521 → 0.0133 ± 0.0018 rad`），同时保护光滑导轨小车位置精度（`x_mae` 降低 **62.9%**），避免全局标量阻尼误刹。
   - **入口文档**：[实验汇总与数据索引](experiments/opr_world_model/README.md) · [整体架构与核心思想推导报告](experiments/opr_world_model/architecture_and_derivations.md) · [闭环潜空间 MPC 实验设计](experiments/opr_world_model/latent_mpc_plan.md) · [保守结构消融原型](experiments/structural_hamiltonian/README.md)。
2. **LeHami 五环境机制检验（2026-11）**：质量－弹簧上，速度平方项在三个种子中均解释了约 80% 的 LeHami 一步动量误差方差。两种降低编码转角的干预都使 70 步物理位置误差上升。[五环境机制检验与干预结果](experiments/lehami_mechanisms/README.md)

## 从这里开始

- [结果索引与四方法对比](docs/RESULTS.md)：指标、报告、动图和适用范围。
- [运行与分阶段训练](docs/TRAINING.md)：安装、数据生成、H-JEPA A→B 流程。
- [文件范围与复现边界](docs/ARTIFACTS.md)：哪些文件入库，哪些需要另行取得。
- [第三方来源与许可](THIRD_PARTY_NOTICES.md)。

## 实验状态

已完成的四方法对比采用同一物理读出评测协议，包含无阻尼、单阻尼和多阻尼验证结果。它们是**单种子、不同模型适配版本**的实验结果，不能视为原论文的完整复现或严格等计算预算排名。

H-JEPA 后续诊断发现无阻尼表征偏静态、预测运动不足，且旧停止率漏检了“角度不动但读出角速度非零”的情况。阅读旧报告时应同时阅读[诊断说明](docs/RESULTS.md#h-jepa-诊断与重训)。

新的 H-JEPA 流程为：

```mermaid
flowchart LR
    A[无阻尼数据联合训练 20000 步] --> G{A 验收通过}
    G --> S[单阻尼联合微调 20000 步]
    G --> M[多阻尼联合微调 20000 步]
```

三个阶段始终保留耗散项，各自进行4000／20000步验收。归档提交记录为 **48085／48086／48087**；这是 **2026-11-09 13:54左右（北京时间）的排队快照**，本次整理没有重新查询服务器或宣称重训完成。

## 目录

```text
experiments/
  damped_pendulum/
    dpbench/       模型、数据、训练和评测实现
    configs/       实验配置与训练协议
    scripts/       数据生成、训练、评测、Slurm 入口
    tests/         软件验证
    third_party/   带来源校验的官方核心代码
    reports/       指标、轨迹、图表、动图和诊断
    studies/       分阶段计划、历史代码快照和运行证据
    output/pdf/    已生成的技术报告
  lehami_mechanisms/
    README.md      五环境机制结论、数值证据与预登记入口
  lehami_official_reproduction/
    scripts/       官方 LeHami 单种子复现脚本
    upstream/      固定版本的相关源码
    reports/       复现对比结果
  structural_hamiltonian/
    models.py      位置相关质量矩阵 + 离线纠偏保守原型实现
    README.md      编码拉直失效诊断、2×2 正交消融与椭圆轨道实验
  opr_world_model/
    opr_models.py  正交端口黎曼世界模型（OPR-WM）完整实现
    README.md      L1–L4 多随机种子 GPU 实验汇总与文献边界说明
    architecture_and_derivations.md  整体架构、核心公式推导与组件对比报告
docs/              导航、运行说明、快照清单
tools/             整理及快照校验工具
```

`studies/` 包含历史配方及当时的源码副本，用于追溯实验；最新 H-JEPA 配方是 `hjepa_staged_retrain_20261109T025341Z`，不是较早的 scratch 配方。历史文档中的“当前状态”仅指其记录时刻。

## 快速检查

```bash
python3 tools/verify_snapshot.py
cd experiments/damped_pendulum
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/test_hjepa_retrain.py tests/test_hjepa_acceptance.py tests/test_comparison_training.py -q
cd ../..
python experiments/structural_hamiltonian/test_properties.py
python experiments/opr_world_model/test_opr_properties.py
```

CUDA 服务器应按环境安装匹配的 PyTorch 2.8.0 构建。数据集、权重和原环境均未放入 Git；默认预检命令不启动训练。详见[运行说明](docs/TRAINING.md)。

## 演示

同一初态下，无阻尼、单阻尼、多阻尼模型的示例；完整指标与四方法演示见[结果索引](docs/RESULTS.md)。

![二维模型三工况](experiments/damped_pendulum/reports/method_comparison_20261109/demos/ours_three_conditions.gif)
