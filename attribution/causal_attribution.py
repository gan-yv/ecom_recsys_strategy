"""M4 策略归因 / 因果分析：在有混淆的场景下估计策略的净增量（ATE）。

半合成实验：用户活跃度 X 同时影响「是否命中新策略」与「是否转化」，构成选择偏差。
我们注入真实 ATE=0.10，然后对比朴素均值差、线性回归调整、PSM 匹配、IPW 四种估计量，
验证因果方法能否纠正混淆偏差、逼近真值。
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    rng = np.random.default_rng(cfg.SEED)
    n = 30000
    true_ate = 0.10

    X = rng.uniform(0, 1, n)  # 活跃度（混淆变量）
    p_treat = sigmoid(3.0 * X - 2.5)
    T = rng.binomial(1, p_treat)
    Y = 0.06 + true_ate * T + 0.12 * X + rng.normal(0, 0.02, n)

    # 朴素均值差（有偏）
    naive = float(Y[T == 1].mean() - Y[T == 0].mean())

    # 线性回归调整：Y ~ T + X
    X2 = X.reshape(-1, 1)
    reg = LinearRegression().fit(np.column_stack([T, X]), Y)
    reg_adj = float(reg.coef_[0])

    # 倾向性得分 + PSM 最近邻匹配（允许放回）
    ps_model = LogisticRegression(max_iter=1000).fit(X2, T)
    ps = ps_model.predict_proba(X2)[:, 1]
    control = np.where(T == 0)[0]
    treated = np.where(T == 1)[0]
    c_order = np.argsort(ps[control])
    c_ps = ps[control][c_order]
    c_y = Y[control][c_order]

    matched = np.empty(len(treated))
    for i, t_idx in enumerate(treated):
        pos = np.searchsorted(c_ps, ps[t_idx])
        if pos == 0:
            matched[i] = c_y[0]
        elif pos == len(c_ps):
            matched[i] = c_y[-1]
        else:
            left, right = c_ps[pos - 1], c_ps[pos]
            matched[i] = c_y[pos - 1] if (ps[t_idx] - left) <= (right - ps[t_idx]) else c_y[pos]
    psm_ate = float(Y[treated].mean() - matched.mean())

    # IPW
    p_clip = np.clip(ps, 1e-6, 1 - 1e-6)
    ipw_ate = float(np.mean(T * Y / p_clip - (1 - T) * Y / (1 - p_clip)))

    estimates = {
        "naive": naive,
        "regression_adjustment": reg_adj,
        "psm": psm_ate,
        "ipw": ipw_ate,
    }
    results = {
        "true_ate": true_ate,
        "n": n,
        "confounder_balance": {
            "mean_x_treated": round(float(X[T == 1].mean()), 4),
            "mean_x_control": round(float(X[T == 0].mean()), 4),
            "mean_x_matched_control": round(float(X[control][c_order][: len(treated)].mean()), 4),
        },
        "estimates": {k: round(v, 6) for k, v in estimates.items()},
        "bias": {k: round(v - true_ate, 6) for k, v in estimates.items()},
    }

    out = cfg.OUTPUTS_DIR / "attribution_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    for k, v in estimates.items():
        print(f"{k:24s} ate={v:.5f} bias={v - true_ate:+.5f}")
    print(f"saved={out}")


if __name__ == "__main__":
    main()
