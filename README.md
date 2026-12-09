# WMtest：耗散视觉动力学实验

整理二维耗散模型与 **LeHami、LeWM、H-JEPA** 的训练代码、配置、验证结果及演示。保留官方核心代码的来源与许可证；原始实验文件按目录归档，新增文档提供阅读和运行入口。

## 最新研究结论

1. **正交端口黎曼世界模型（`OPR-WM` 双支柱架构，2026-12）**：针对高维无解码器视觉潜空间，删除 `initial_qp` 与 `HistoryContextNet` 两大黑盒修正网，收敛为**无损过参数化流形几何主干**（零求逆特征伸缩度规 + 保范零耗散管状法向投影 `M4` $\Delta K_\perp \equiv 0$ + 四阶速度与能量平坦化 `M2/M3`）与**尺度及动势能比例双不变的三参数能量账本**（`M1` FWL 回归 + `SE(2.0)` 显著性门控 + 无上下文方向投影低秩 Cayley `M5-v2`）。在 L40 GPU 三独立随机种子评测中：
   - **零样本六档阻尼盲测（`L1` & `P1`，仅无阻尼视频训练 20,000 步，3 种子）**：无阻尼 `Test-A` 32 秒角 MAE 降至 **`0.2311 ± 0.0282 rad`**（能量保持率 `0.978`，全视野 `H=32/80/160/320` 全面反超官方 `LeWM` `0.2508` 与 `LeHami` `0.3043`）；六档混合 `Test-Multi (768)` 32 秒角 MAE 砍半至 **`0.0981 ± 0.0048 rad`**（较 `LeHami` 降低 **81.1%**），单阻尼 $b=0.2$ 降至 **`0.0696 ± 0.0039 rad`（`-89.1%`）**，六档阻尼零标定盲测 `RMSE = 0.0178 ± 0.0043 s⁻¹`（优于 4 类无学习包络/衰减基线 **17×–60×**）。
   - **纯摩擦做功补偿正倒放精炼（`L2`）与五环境长程外推（`L4`，各 3 种子）**：100% 剔除 $b=0$ 视频训练后，做功补偿平坦化 `M2-Parity` 将动势能比例收敛至 **`0.9897 ± 0.0031`**、强阻尼 $b=1$ 中位数达 **`1.0097 ± 0.0003`**（未见 $b=0$ 中位数 `0.0000 ± 0.0000`）、未见无阻尼 `Test-A` 误差降低 **36.9%**（`0.4433 ± 0.0366 rad`）；五环境像素从头训练全部消除 `4.8×–54.6×` 末段振幅爆炸。
   - **局部关节摩擦 `Cart-Pole`（`L3` `M5-v2`，15,000 步 3 种子，零上下文网络）**：纯位置单位耗散方向场与光滑小车平移自发呈 **`88.04° ± 0.17°` 正交**，保住 **`98.2% ± 0.3%`** 小车水平守恒动量（位置误差 `0.0103 ± 0.0001`，较全局标量阻尼优 **6.3×**），阻尼末段摆角误差降低 **69.5%–75.9%**。
   - **入口文档**：[实验汇总与数据索引](experiments/opr_world_model/README.md) · [双支柱架构与核心公式推导报告](experiments/opr_world_model/architecture_and_derivations.md) · [在线摩擦辨识与闭环潜空间 MPC](experiments/opr_world_model/latent_mpc_plan.md) · [保守结构消融原型](experiments/structural_hamiltonian/README.md)。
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
