# delta-v-diag v0.4.0

**在线阅读**：[GitHub](https://github.com/johboby/delta-v-diag-mvp) ｜ [Gitee](https://gitee.com/deepcy/delta-v-diag-mvp) ｜ [GitCode](https://gitcode.com/a313136031/delta-v-diag-mvp)
**详细文档**：[docs/index.md](docs/index.md)

![GitHub](https://img.shields.io/badge/GitHub-johboby-181717?logo=github) ![Gitee](https://img.shields.io/badge/Gitee-deepcy-C71D23?logo=gitee) ![GitCode](https://img.shields.io/badge/GitCode-a313136031-0096FF) ![License](https://img.shields.io/badge/License-MIT-green)


GP-UCB 轨迹的 ΔV(t) 符号预警诊断工具。回答一个问题：**这条轨迹上的 gain 符号，
能否被 ΔV(t) 预警？** 输出适用条件判定、逐 t 判别力或零参数规则、sep 失效归因，
以及校准值的可信度。

## 定位与边界

| 项 | 内容 |
|---|---|
| 用户 | BO 研究者 / AutoML 工程师 |
| 输入 | 单条轨迹 `trajectory@1` 或轨迹批次 `batch@1`；路径或 stdin |
| 输出 | 终端报告 / 结构化 JSON / 单页 HTML |
| 数据 | 解析 benchmark 与 RKHS 合成场，**不接入真实 HPO** |
| 依赖 | numpy + Python 标准库 |

**不做**：策略选择、自动调参、真实任务接入、理论最优 MF-BO、LLM 先验对照、
C115 的 Q 多项式根判定、**低置信弃权机制**（见下）。

## 运行

```bash
python3 delta_v_diag.py --selftest                 # 统计核心自检
python3 run_calibration.py                         # 嵌套收敛 / 弃权主判据 / 独立确认
python3 check_abstain_exploratory.py               # 探索性逐格 Holm 检查
python3 export_calibration.py                      # 导出只读校准基线
python3 export_batch.py                            # 导出真实轨迹批次
python3 make_single_demo.py                        # 抽取 3 条单轨迹演示输入

python3 delta_v_diag.py data/demo_batch.json \
        --html demo_report.html --json data/demo_result.json
python3 delta_v_diag.py data/demo_batch.json --grid split/fourier/600 \
        --html data/grid_report.html --json data/grid_result.json
python3 delta_v_diag.py data/single_0.json --html data/single_0.html
cat data/single_0.json | python3 delta_v_diag.py -     # stdin 集成
```

`--calibration PATH` 可覆盖校准基线路径。

## 输入 schema

### `delta-v-diag/trajectory@1`（单条）

```json
{
  "schema": "delta-v-diag/trajectory@1",
  "cell": "唯一标识", "grid": "split/fourier/600",
  "gain_mode": "split | joint",
  "field_type": "world_diff | lowdim_kernel",
  "np_scale": 600, "kernel": "RBF", "d": 3,
  "T": 8,
  "dV": [0.0027, "...", 0.0040],
  "gain_T": 1.0
}
```

`gain_T` **可选**：提供时只作「末步规则是否与标签一致」的单点核对，
不上报为 AUC 或准确率。

### `delta-v-diag/batch@1`（批次）

`rows[]` 每项含 `cell` / `grid` / `gain_mode` / `field_type` / `np_scale` /
`dV`（T 步序列）/ `gain_T`（**每条轨迹一个标量标签** 1.0 / 0.0）。
AUC 与零参数一致率在**固定 t 上跨轨迹**计算。

## 诊断口径与理论对应

| 模块 | 口径 | 来源 |
|---|---|---|
| 适用条件 | `gain == split` 为可加型必要条件；低维场为唯一实质失效轴；`np` 仅调制强度 | C145 / C149 / C153 / C155 |
| ΔV 预警 | 零参数规则 1[ΔV(t)>0]，跨样本 AUC + 分层 bootstrap CI | C44 / C139 |
| sep 诊断 | ΔV(T) 在 y=1 / y=0 两组的标准化均值差；与 AUC 的 Spearman + 置换 p | C154 |
| 初始不可判别 | t=1 近随机 | C35 |
| 预期判别力 | 按条件匹配只读校准格，给出主检验 AUC(t=8) 与 CI | C153 / C154 |

**v0.1 草案 → v0.2 已修正的两处口径错误**：
1. AUC 不是单条轨迹内跨时间点，而是跨样本、固定 t；`rank_auc` 与研究报告
   `run_pi33.auc` 在 8 个 t 上零偏差。
2. `np ≥ 200` 不是 pass/fail —— C153 的 2×2×2 全析因给出二阶 `gain`×h
   交互在 200 / 600 两层量级相同（+0.1027 / +0.1011）。

`sep` 亦按 C154 定义为**世界间**标准化均值差，不是 μ 场的池间差。

## v0.3 → v0.4：校准可信度与一个被否定的功能

**v0.3** 修复 `--grid` 筛选后分格表仍列全 8 格的缺陷，兑现「输入一条轨迹」
（`trajectory@1` 模式），声明单条轨迹不可计算 AUC，引入只读校准基线，
并支持 stdin / `--calibration`。

**v0.4 三项结论**（由 `run_calibration.py` 预注册判定，规则写死于 `DECIDE`）：

| 项 | 结果 |
|---|---|
| 嵌套收敛 | 同一 RNG 流内按 `seed<k` 取子集，8 格平均绝对偏差逐档递减：k=3 **0.0740**、6 **0.0526**、12 **0.0442**、24 **0.0137**、48 **0.0000**（精确复现主检验，最大偏差 0.0）。log-log 斜率 −3.4291 受 k=48 端点影响，**不是一般统计收敛律** |
| 弃权机制 | 按格内标准化 `\|ΔV(8)\|/sd` 分 5 层，最低层一致率 **0.5279**、最高层 **0.5563**，置换 **p=0.0975 ≥ 0.05** ⇒ 按预注册规则**不设弃权阈值**，末步预警保持硬判定 |
| 探索性线索 | 逐格 Holm 后 **2/8** 显著（均为 np=200 的 split 格）、4/8 正向；明确记为事后线索，不据此启用功能 |

**口径修正（重要）**：`export_batch.py` 的 `n_seed=6` 与主检验 `n_seed=48`
**不构成嵌套子样本** —— `collect()` 的 RNG 消费顺序随 `n_seed` 改变，
84 个共同键中仅 **12** 个 ΔV 序列逐位一致、**21** 个标签不同。
此前「样本量不同，不横比」的说法已精确化，两套数值不可比较的原因不只是样本量。

报告据此给出**复测偏差量级**：按当前诊断口径的每格样本量取最近嵌套档
（不插值），例如 84 条对应 k=6，平均偏差 0.0526、最大 0.1192；
单轨迹模式给 k=24 档（0.0137 / 0.0222）作为小批次复测的量级参考。
混合口径明确标注「不表示精确复现」——旧版曾因总轨迹数与主检验配对数
同为 672 而误报偏差 0.0000，已修正。

## 已知限制

- **校准基线不横比**：预期判别力来自主检验 `n_seed=48`；演示批次
  `n_seed=6` 仅用于验证诊断链路，两套数值不可比较，校准值也不是单条
  轨迹的实测判别力。
- 全批次混合口径下不输出适用条件判定，须用 `--grid` 逐格判定；
  `sep_association` 始终是 8 格全库量。
- sep 是统计关联与分解一致，不是从 GP 后验导出的解析定理。
- 单翻转、二阶交互的普适性不得外推到真实任务。

## 相关项目

- [hybrid-ai-v05](https://github.com/johboby/hybrid-ai-v05) — 混合AI前沿架构落地方案研究与参考实现
- [reproducibility-checklist](https://github.com/johboby/reproducibility-checklist) — 环境/数据/代码/口径/运行方式逐项核查
- [a-rsi-deliverables](https://github.com/johboby/a-rsi-deliverables) — 审计式研究交付归档与 AuditStudio MVP

## 联系与交流

- **公众号**：揽月界（企业介绍与产品动态）
- **邮箱**：samhoclub@163.com
- **微信**：cy321one
- **博客**：https://johboby.github.io/lanyuejie-blog/
- **问题反馈**：提交 [Issues](https://github.com/johboby/delta-v-diag-mvp/issues)，或通过邮箱/微信联系
