"""M1 特征工程：从行为埋点构造「曝光样本」，严格按时间因果生成特征，避免未来信息泄漏。

标签定义：
- click：该次曝光后，同一会话内同一商品是否发生点击（click / add_cart / order / pay）。
- rel：排序相关性，0=未点击，1=点击，2=下单/支付。

特征口径：所有 running 统计量只使用「当前曝光之前」的事件。
"""

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

FEATURE_COLUMNS = [
    "user_view_cnt",
    "user_click_cnt",
    "user_ctr",
    "user_cat_view_cnt",
    "user_cat_click_cnt",
    "user_cat_ctr",
    "user_avg_click_price",
    "item_view_cnt",
    "item_click_cnt",
    "item_ctr",
    "item_price",
    "price_gap",
    "cat_code",
    "channel_app",
    "channel_web",
    "channel_h5",
    "channel_miniprogram",
    "hour",
    "dow",
    "is_weekend",
    "pos_in_session",
]

BASE_COLUMNS = [
    "session_id",
    "user_id",
    "product_id",
    "category_id",
    "ts",
    "event_date",
    "label",
    "rel",
]


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def load_events(path: Path) -> list[dict]:
    events = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    events.sort(key=lambda e: e["ts"])
    return events


def build_dataset(events_path: Path, out_path: Path) -> int:
    events = load_events(events_path)

    # 会话级正样本集合（仅用于打标签，特征不使用未来信息）
    sess_clicked = defaultdict(set)
    sess_ordered = defaultdict(set)
    for e in events:
        if e["event_type"] in ("click", "add_cart", "order", "pay"):
            sess_clicked[e["session_id"]].add(e["product_id"])
        if e["event_type"] in ("order", "pay"):
            sess_ordered[e["session_id"]].add(e["product_id"])

    user_view = defaultdict(int)
    user_click = defaultdict(int)
    user_cat_view = defaultdict(int)
    user_cat_click = defaultdict(int)
    user_clicked_price_sum = defaultdict(float)
    user_clicked_price_cnt = defaultdict(int)
    item_view = defaultdict(int)
    item_click = defaultdict(int)
    sess_view_pos = defaultdict(int)

    rows = []
    for e in events:
        if e["event_type"] != "view":
            if e["event_type"] == "click":
                u = e["user_id"]
                user_click[u] += 1
                user_cat_click[(u, e["category_id"])] += 1
                item_click[e["product_id"]] += 1
                user_clicked_price_sum[u] += float(e["price"])
                user_clicked_price_cnt[u] += 1
            continue

        u = e["user_id"]
        p = e["product_id"]
        c = e["category_id"]
        sid = e["session_id"]

        uvc = user_view[u]
        ucc = user_click[u]
        cat_key = (u, c)
        cuvc = user_cat_view.get(cat_key, 0)
        cucc = user_cat_click.get(cat_key, 0)
        uacp = safe_div(user_clicked_price_sum[u], user_clicked_price_cnt[u])
        ivc = item_view[p]
        icc = item_click[p]

        item_price = float(e["price"])
        cat_code = int(c[4:])
        ch = e["channel"]
        ts_ms = int(e["ts"])
        dt = datetime.fromtimestamp(ts_ms / 1000)

        clicked = p in sess_clicked[sid]
        ordered = p in sess_ordered[sid]
        label = 1 if clicked else 0
        rel = 2 if ordered else (1 if clicked else 0)
        pos = sess_view_pos[sid]

        rows.append(
            {
                "session_id": sid,
                "user_id": u,
                "product_id": p,
                "category_id": c,
                "ts": ts_ms,
                "event_date": e["event_date"],
                "label": label,
                "rel": rel,
                "user_view_cnt": uvc,
                "user_click_cnt": ucc,
                "user_ctr": safe_div(ucc, uvc),
                "user_cat_view_cnt": cuvc,
                "user_cat_click_cnt": cucc,
                "user_cat_ctr": safe_div(cucc, cuvc),
                "user_avg_click_price": round(uacp, 4),
                "item_view_cnt": ivc,
                "item_click_cnt": icc,
                "item_ctr": safe_div(icc, ivc),
                "item_price": item_price,
                "price_gap": round(uacp - item_price, 4),
                "cat_code": cat_code,
                "channel_app": 1 if ch == "app" else 0,
                "channel_web": 1 if ch == "web" else 0,
                "channel_h5": 1 if ch == "h5" else 0,
                "channel_miniprogram": 1 if ch == "miniprogram" else 0,
                "hour": dt.hour,
                "dow": dt.weekday(),
                "is_weekend": 1 if dt.weekday() >= 5 else 0,
                "pos_in_session": pos,
            }
        )

        # 更新曝光计数（当前曝光之后才可见）
        user_view[u] += 1
        user_cat_view[cat_key] += 1
        item_view[p] += 1
        sess_view_pos[sid] += 1

    fieldnames = BASE_COLUMNS + FEATURE_COLUMNS
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    return len(rows)


def main() -> None:
    n = build_dataset(cfg.EVENTS_FILE, cfg.IMPRESSIONS_FILE)
    print(f"impressions={n} out={cfg.IMPRESSIONS_FILE}")
    print(f"features={len(FEATURE_COLUMNS)}")


if __name__ == "__main__":
    main()
