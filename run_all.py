"""一键跑通 M0-M5 全流程，并输出各模块结果摘要。"""

import json
import subprocess
import sys
from pathlib import Path

import config as cfg

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("M0 数据生成", "data_generator/generate_events.py"),
    ("M1 特征工程", "feature_engineering/build_dataset.py"),
    ("M2 排序与离线评测", "ranking/train_rank.py"),
    ("M3 模拟在线 A/B", "ab_test/ab_simulation.py"),
    ("M4 策略归因 / 因果", "attribution/causal_attribution.py"),
    ("M5 指标异常检测", "anomaly_detection/detect_anomalies.py"),
]


def main() -> None:
    for name, rel in STEPS:
        print(f"\n===== {name} =====")
        result = subprocess.run([PY, str(ROOT / rel)], cwd=str(ROOT))
        if result.returncode != 0:
            print(f"[失败] {name} 退出码 {result.returncode}")
            sys.exit(result.returncode)

    print("\n===== 结果摘要 =====")
    for fname, keys in [
        ("ranking_metrics.json", ["n_train", "n_test", "test_click_rate", "models"]),
        ("ab_results.json", ["lift_pp", "p_value", "ci_95", "min_sample_per_group", "achieved_power"]),
        ("attribution_results.json", ["true_ate", "estimates", "bias"]),
        ("anomaly_results.json", ["traffic", "conversion"]),
    ]:
        path = cfg.OUTPUTS_DIR / fname
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            print(f"\n[{fname}]")
            print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
