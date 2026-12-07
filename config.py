"""项目统一配置：路径、随机种子与数据生成默认参数。"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

EVENTS_FILE = DATA_DIR / "events.jsonl"
IMPRESSIONS_FILE = DATA_DIR / "impressions.csv"

SEED = 42
GEN_START_DATE = "2026-11-08"

# 异常检测的注入方案（同时作为评测 ground truth）：
# TRAFFIC_ANOMALIES 对某天的会话流量做乘性扰动；CONVERSION_ANOMALIES 对某天的下单转化率做乘性扰动。
TRAFFIC_ANOMALIES = {6: 2.2, 13: 0.3, 20: 1.8, 26: 0.45}
CONVERSION_ANOMALIES = {17: 0.35}

