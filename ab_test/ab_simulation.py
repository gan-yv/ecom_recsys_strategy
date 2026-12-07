"""M3 模拟在线 A/B 实验：随机分流 + 双样本比例检验 + 功效分析。

说明：这是对「策略上线效果评估」方法论的模拟。我们在两组的转化率里注入已知的
2.0pp 提升（10% -> 12%），然后走一遍标准 A/B 流程，验证假设检验能否正确检出、
置信区间是否覆盖真值，并给出最小样本量与功效。该模块用于展示实验设计能力，
与 M2 的离线评测互补（M2 评估的是真实测试集上的排序质量）。
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


def min_sample_size(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> float:
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    num = (z_a + z_b) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1))
    den = (p1 - p0) ** 2
    return num / den


def achieved_power(n: int, p0: float, p1: float, alpha: float = 0.05) -> float:
    z_a = stats.norm.ppf(1 - alpha / 2)
    se = math.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
    return float(stats.norm.cdf((p1 - p0) / se - z_a) + stats.norm.cdf(-(p1 - p0) / se - z_a))


def main() -> None:
    rng = np.random.default_rng(cfg.SEED)
    n = 20000
    p0, p1 = 0.10, 0.12

    y0 = rng.binomial(1, p0, n)
    y1 = rng.binomial(1, p1, n)
    r0 = float(y0.mean())
    r1 = float(y1.mean())
    diff = r1 - r0

    p_pool = (y0.sum() + y1.sum()) / (2 * n)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n + 1 / n))
    z = diff / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    z_crit = stats.norm.ppf(0.975)
    ci_low = diff - z_crit * se
    ci_high = diff + z_crit * se

    n_min = min_sample_size(p0, p1)
    power = achieved_power(n, p0, p1)

    results = {
        "n_per_group": n,
        "control_rate": round(r0, 6),
        "treatment_rate": round(r1, 6),
        "lift_pp": round(diff * 100, 4),
        "relative_lift": round(diff / p0, 4),
        "z_stat": round(float(z), 4),
        "p_value": round(float(p_value), 6),
        "ci_95": [round(ci_low, 6), round(ci_high, 6)],
        "significant_at_0.05": bool(p_value < 0.05),
        "min_sample_per_group": round(n_min, 1),
        "achieved_power": round(power, 4),
        "true_lift_pp": (p1 - p0) * 100,
    }

    out = cfg.OUTPUTS_DIR / "ab_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"control={r0:.4f} treatment={r1:.4f} lift={diff*100:.3f}pp "
        f"z={z:.3f} p={p_value:.5f} ci=[{ci_low:.4f},{ci_high:.4f}]"
    )
    print(f"min_sample_per_group={n_min:.0f} achieved_power={power:.3f}")
    print(f"saved={out}")


if __name__ == "__main__":
    main()
