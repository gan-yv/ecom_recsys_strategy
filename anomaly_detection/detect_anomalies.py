"""M5 指标异常检测：对日度流量与转化率做鲁棒 z-score 检测，并与注入异常对比。

检测逻辑：median + MAD 的鲁棒 z-score（阈值 3σ），避免少数异常点拉高均值影响判定。
ground truth 来自 config 中注入的异常日期，用于计算精确率 / 召回率 / F1。
"""

import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


def robust_z(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return (values - med) / (1.4826 * mad + 1e-9)


def prf(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(a and b for a, b in zip(y_true, y_pred))
    fp = sum((not a) and b for a, b in zip(y_true, y_pred))
    fn = sum(a and (not b) for a, b in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def main() -> None:
    day_events = defaultdict(int)
    day_clicks = defaultdict(int)
    day_orders = defaultdict(int)
    with cfg.EVENTS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            d = e["event_date"]
            day_events[d] += 1
            if e["event_type"] == "click":
                day_clicks[d] += 1
            elif e["event_type"] == "order":
                day_orders[d] += 1

    days = sorted(day_events.keys())
    traffic = np.array([day_events[d] for d in days], dtype=float)
    conversion = np.array(
        [day_orders[d] / day_clicks[d] if day_clicks[d] else 0.0 for d in days], dtype=float
    )

    start = datetime.strptime(cfg.GEN_START_DATE, "%Y-%m-%d")
    gt_traffic = {
        (start + timedelta(days=d)).strftime("%Y-%m-%d") for d in cfg.TRAFFIC_ANOMALIES
    }
    gt_conversion = {
        (start + timedelta(days=d)).strftime("%Y-%m-%d") for d in cfg.CONVERSION_ANOMALIES
    }

    def detect(values: np.ndarray, gt_dates: set) -> dict:
        z = robust_z(values)
        flags = (np.abs(z) > 3.0).astype(int)
        flagged = [days[i] for i in range(len(days)) if flags[i]]
        y_true = [1 if days[i] in gt_dates else 0 for i in range(len(days))]
        metrics = prf(y_true, flags.tolist())
        return {
            "series": [{"date": days[i], "value": round(float(values[i]), 4), "z": round(float(z[i]), 3), "flag": int(flags[i])} for i in range(len(days))],
            "flagged_dates": flagged,
            "ground_truth_dates": sorted(gt_dates),
            **metrics,
        }

    traffic_res = detect(traffic, gt_traffic)
    conversion_res = detect(conversion, gt_conversion)

    results = {
        "days": len(days),
        "threshold": 3.0,
        "traffic": traffic_res,
        "conversion": conversion_res,
    }

    out = cfg.OUTPUTS_DIR / "anomaly_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, res in [("traffic", traffic_res), ("conversion", conversion_res)]:
        print(
            f"{name:12s} flagged={res['flagged_dates']} "
            f"precision={res['precision']} recall={res['recall']} f1={res['f1']}"
        )
    print(f"saved={out}")


if __name__ == "__main__":
    main()
