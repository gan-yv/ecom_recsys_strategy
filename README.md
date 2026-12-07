# 电商推荐排序与策略评估

在模拟电商行为数据上，完整走通「特征工程 → 排序模型 → 离线评测 → 在线 A/B 实验 → 策略归因/因果分析 → 指标异常检测」的策略闭环。面向算法实习生的推荐/排序、实验评估、归因因果方向。

## 核心结果（真实运行，种子可复现）

| 模块 | 结果 |
| --- | --- |
| 数据规模 | 30 天 / 8,000 用户 / 800 商品 / 294,688 条行为事件 / 169,162 条曝光样本 |
| 排序模型 | GBDT AUC 0.6546，较热度基线 +0.111，较随机 +0.158；NDCG@10 0.590，较热度基线 +18% |
| 在线 A/B（模拟） | 策略转化提升 1.96pp（95% CI 1.35–2.57pp，p<0.0001），最小样本量 3,838/组 |
| 策略归因 | 真值 ATE=0.10；朴素均值差偏差 +0.027，PSM/IPW/回归调整偏差均 <0.001 |
| 异常检测 | 4/4 流量异常 + 1/1 转化异常全部召回，精确率/召回率/F1=1.0 |

## 技术栈

Python、pandas、NumPy、scikit-learn（GBDT / LogisticRegression / LinearRegression）、scipy（假设检验与功效分析）、鲁棒 z-score 异常检测。

## 里程碑

- **M0 数据生成**：注入「用户-品类偏好 + 价格敏感度」的可解释信号，使排序模型有真实可学的规律；同时在指定日期注入流量/转化率异常。
- **M1 特征工程**：曝光样本的用户/商品统计特征严格按时间因果口径生成，只用当前曝光之前的事件，杜绝未来信息泄漏；标签取自同一会话后续点击/下单行为。
- **M2 排序与离线评测**：随机 / 热度 / 品类亲和 3 个基线与 GBDT 对比，时间切分（前 80% 训练、后 20% 测试），指标 AUC、NDCG@10、Hit@10。
- **M3 模拟在线 A/B**：随机分流 + 双样本比例检验 + 置信区间 + 最小样本量与功效分析。
- **M4 策略归因 / 因果**：在活跃度混淆的选择偏差下，对比朴素均值差、回归调整、PSM 匹配、IPW 四种 ATE 估计量，验证因果方法纠正混淆的能力。
- **M5 指标异常检测**：日度流量与转化率上的 median+MAD 鲁棒 z-score 检测，与注入异常对比计算 P/R/F1。

## 目录结构

```text
ecom_recsys_strategy/
├── data_generator/      M0 带偏好的埋点生成
├── feature_engineering/ M1 因果特征 + 标签
├── ranking/             M2 GBDT 排序 + 离线评测
├── ab_test/             M3 模拟在线 A/B
├── attribution/         M4 策略归因 / 因果
├── anomaly_detection/   M5 指标异常检测
├── docs/                架构与设计说明
├── outputs/             各模块 JSON 结果（已提交）
├── data/                生成数据（全量本地生成，不提交）
├── run_all.py           一键跑通全流程
└── config.py            统一路径 / 种子 / 异常方案配置
```

## 运行方式

建议使用虚拟环境：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
python run_all.py
```

也可以单独运行某个模块，例如：

```bash
python data_generator/generate_events.py
python feature_engineering/build_dataset.py
python ranking/train_rank.py
python ab_test/ab_simulation.py
python attribution/causal_attribution.py
python anomaly_detection/detect_anomalies.py
```

## 质量说明

- 全流程固定随机种子，数据由脚本生成，可复现；`data/` 全量文件不提交，运行脚本即可重建。
- 所有指标来自真实运行日志，结果 JSON 保存在 `outputs/`。
- 特征工程严格按时间因果口径，避免泄漏；排序评测使用时间切分而非随机切分。
