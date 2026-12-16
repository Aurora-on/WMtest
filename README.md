# WMtest：耗散视觉动力学实验

整理二维耗散模型与 **LeHami、LeWM、H-JEPA** 的训练代码、配置、验证结果及演示。保留官方核心代码的来源与许可证；原始实验文件按目录归档，新增文档提供阅读和运行入口。

## 最新研究结论

1. **正交端口黎曼世界模型（`OPR-WM`，2026-12）**：在无物理坐标标签、无阻尼标签、无图像解码器的 32 维视觉潜空间（`L3` 小车摆为 24 维）中，由非可分离特征伸缩度规哈密顿核、横向保范速度稳定端口（保留门控小步转向 `conserve_e` 与无门控雅可比切向投影 `jacobian_proj` 两套可选路径）及 17 个内点上的三参数能量回归阻尼账本（`M1` + `2.0 * SE` 阈值门控）组成。多随机种子与结构消融实测结果如下：
   - **仅无阻尼视频训练的六档阻尼评测（`L1`，20,000 步，3 种子）**：短时域 `H=[24,32,44]` 二阶段配方在测试集上无阻尼 `Test-A` 32 秒角 MAE 均值为 `0.2311 rad`（`0.194 / 0.262 / 0.238`，停滞均值 `2.0/128`），单阻尼 `Test-Single` ($b=0.2$) 为 `0.0696 rad`（低于未见阻尼的本仓改写版 `LeHami` `0.3043/0.6360` 与 `LeWM` `0.6770/0.7870`，但高于专门在 $b=0.2$ 上训练的 `LeWM` `0.048`），六档混合 `Test-Multi (768)` 为 `0.0981 rad`（静止基线 `0.343 rad`），阻尼估计 `RMSE` 均值为 `0.0178 s⁻¹`。将二阶段回放时域扩至 `H=[24,44,76]`（`w_jac=0`，3 种子）后：门控转向 `conserve_e` 在锁定测试集 `Test-A / Test-Single / Test-Multi` 上均值降至 `0.1821 / 0.0685 / 0.0878 rad`（停滞 `2.3 / 0.0 / 2.7`，不带起点动能缩放 `CentF18_SE20` 为 `0.2089 / 0.0694 / 0.0936`）；无门控雅可比切向投影 `jacobian_proj` 在 `Test-A / Test-Single / Test-Multi` 上均值为 `0.1710 / 0.0685 / 0.0860 rad`（`Test-A` 逐种子 `0.200 / 0.153 / 0.160`，不带起点缩放 `CentF18_SE20` 均值为 `0.2013 / 0.0693 / 0.0924`，阻尼 `RMSE` 均值为 `0.0156 s⁻¹`），3 个种子全部验证与测试子集停滞数均为 `0/0/0`，但逐种子极差大于 `conserve_e`。
   - **保守核离面机制、度规、位置投影与平行漂移补救消融（`Val-Long`，`seed=0`）**：关闭横向步时，OPR 保守核一步雅可比最大特征值模长中位数为 `1.1786`（10 步随机法向增益 `5.833`，主要由 $\partial^2 K/\partial q^2$ 的 `10–15` 个负法向特征方向及高能带 `V_qq` 的 `1` 个负特征方向驱动），开启横向速度投影后 10 步法向增益降至 `0.685`；从头关闭度规训练 20,000 步 + 二阶段使 `Val-Long` 无阻尼 32 秒误差恶化至 `0.6722`、阻尼 `RMSE` 恶化至 `0.0514`（保留度规）；将位置硬投影放入推演（含 16-NN 局部 PCA 零训练替代及训练环内 `q1 ← A(q1)` 重训）均使无阻尼 32 秒误差退化至 `0.3434–0.6773`（否定位置硬投影）。进一步用 $r_\perp=(I-DA)(q-A(q))$ 滤除切向分量并在速度级施加无死区弧长比例 Baumgarte 向内微倾（`2026-12-11`），零重训即可将管内步数占比从 `8.4%` 拉回 `85.8%`、`seed=0 Val-Long b=0` 降至 `0.1427`，配合可学习连续松弛率二阶段重训降至 `0.1245`（无起点缩放 `0.1862`，停滞 `0`），逼近由实测起点能量误差决定的真实单摆非线性周期下界（`0.116–0.129 rad`）。
   - **纯阻尼训练（`L2`，无 $b=0$ 训练视频，3 种子）与局部摩擦小车摆（`L3`，3 种子）**：`L2` 做功补偿精炼 `M2-Parity` 在 `Test-Multi` 均值为 `0.237 rad`、未见 `Test-A` 为 `0.443 rad`，但 `SE(2.0)` 门控将大部分弱阻尼 $b=0.05$ 清零（该档误差 `0.548` 接近静止线 `0.537`）；`L3` 秩-1 方向耗散经 `w_jac=0.003` + $DA_{\tan}(q)^3$ 法向泄漏修复（`M5-v3`，瓶颈 12 维不变、有效秩自动降至 `2.0`、去掉 `.clamp(0,12)` 上限兜底）后，3 个种子耗散方向距 2D 物理切平面夹角由 `58.4°` 降至 `6.1°`（`6.4°/5.4°/6.6°`）、距广义摆轴力矩余向量方向 $e_\theta^\perp$ 由 `59.4°` 降至 `7.4°`、与小车平移方向 $e_x$ 呈 `87.2°`，四档摩擦估计幅值在 3 个种子上全部恢复严格单调递增，`test_48grp`（`SE 2.0`）小车误差 `0.0108`（动量保持率 `0.964`，优于全局标量阻尼 `0.0645 / 0.805`）、有摩擦末段摆角误差由 `0.0391` 降至 `0.0281`、全程摆角由 `0.0745` 降至 `0.0697`，但无摩擦轨迹摆角误差仍高于纯保守核（`0.1179` vs `0.0934`）；`L4` 为 12-05 旧版模型结果（5 环境中 4 个 4 倍视野优于从头训 `LeHami`，`pendulum_multi_v2` 落败），`P3` 闭环控制任务本身尚未解通（真实物理规划器保持率仅 `4.2%`）。
   - **入口文档**：[实验汇总与数据索引](experiments/opr_world_model/README.md) · [架构与公式推导核对](experiments/opr_world_model/architecture_and_derivations.md) · [闭环潜空间 MPC 实验记录](experiments/opr_world_model/latent_mpc_plan.md) · [保守结构消融原型](experiments/structural_hamiltonian/README.md)。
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
