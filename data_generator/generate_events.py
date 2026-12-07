"""M0 数据生成器：生成带用户偏好的电商用户行为埋点事件。

事件类型沿用 rtdw_data_agent 的字段设计：view / click / add_cart / order / pay，
但为每个用户注入「品类偏好 + 价格敏感度」的可解释信号，使排序模型有真实可学的规律。
同时在部分日期注入流量 / 转化率异常，供异常检测模块评测。
"""

import argparse
import json
import math
import random
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

CHANNELS = ["app", "web", "h5", "miniprogram"]
CHANNEL_WEIGHTS = [0.42, 0.28, 0.15, 0.15]
N_CATEGORIES = 20

PRICE_BAND_TARGET = {"low": 45.0, "mid": 150.0, "high": 520.0}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def build_catalog(n_products: int, rng: random.Random) -> dict:
    """商品表：品类、隐式热度、价格（右偏分布）。"""
    catalog = {}
    for i in range(1, n_products + 1):
        pid = f"p{i:06d}"
        category_id = f"cat_{(i - 1) % N_CATEGORIES + 1:03d}"
        popularity = rng.uniform(0.0, 1.0)
        price = round(min(max(rng.lognormvariate(4.3, 0.75), 9.9), 1999.0), 2)
        catalog[pid] = {
            "product_id": pid,
            "category_id": category_id,
            "popularity": popularity,
            "price": price,
        }
    return catalog


def build_users(n_users: int, rng: random.Random) -> dict:
    """用户表：偏好品类集合、价格档位、活跃度。"""
    users = {}
    for i in range(1, n_users + 1):
        uid = f"u{i:08d}"
        n_pref = rng.randint(2, 4)
        prefs = set(rng.sample(range(1, N_CATEGORIES + 1), n_pref))
        price_band = rng.choice(["low", "mid", "high"])
        activity = rng.uniform(0.5, 1.5)
        users[uid] = {"prefs": prefs, "price_band": price_band, "activity": activity}
    return users


def build_category_index(catalog: dict) -> dict:
    """按品类索引商品，便于按热度加权抽样。"""
    cat_products = {}
    for pid, p in catalog.items():
        cat_products.setdefault(p["category_id"], []).append((pid, p["popularity"]))
    return cat_products


def daily_traffic_factor(day_idx: int, rng: random.Random) -> float:
    """日流量系数 = 周末季节性 x 随机噪声 x 注入异常。"""
    dow = day_idx % 7
    seasonal = 1.25 if dow in (5, 6) else 1.0
    noise = rng.uniform(0.85, 1.15)
    factor = seasonal * noise
    if day_idx in cfg.TRAFFIC_ANOMALIES:
        factor *= cfg.TRAFFIC_ANOMALIES[day_idx]
    return factor


def make_event(
    event_id: str,
    event_type: str,
    user_id: str,
    session_id: str,
    product: dict,
    channel: str,
    quantity: int,
    ts: datetime,
) -> dict:
    return {
        "event_id": event_id,
        "event_type": event_type,
        "user_id": user_id,
        "session_id": session_id,
        "product_id": product["product_id"],
        "category_id": product["category_id"],
        "channel": channel,
        "price": product["price"],
        "quantity": quantity,
        "ts": int(ts.timestamp() * 1000),
        "event_date": ts.strftime("%Y-%m-%d"),
    }


def generate_session(
    user_id: str,
    user: dict,
    catalog: dict,
    cat_products: dict,
    day_idx: int,
    day_date: datetime,
    rng: random.Random,
) -> list[dict]:
    """生成一个会话的完整行为流（浏览 → 点击 → 加购 → 下单 → 支付）。"""
    session_id = f"s{uuid.uuid4().hex[:16]}"
    channel = rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS, k=1)[0]

    hour = rng.randint(8, 22)
    cursor = day_date + timedelta(hours=hour, minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))

    n_views = rng.randint(8, 24)
    intent = rng.uniform(0.30, 0.85)
    target_price = PRICE_BAND_TARGET[user["price_band"]]
    pref_cats = [f"cat_{c:03d}" for c in user["prefs"]]

    events = []
    viewed = set()
    for _ in range(n_views):
        # 选品：偏好品类 vs 全站探索
        if rng.random() < intent:
            cat_id = rng.choice(pref_cats)
        else:
            cat_id = f"cat_{rng.randint(1, N_CATEGORIES):03d}"

        items = cat_products[cat_id]
        pids = [x[0] for x in items]
        pops = [x[1] for x in items]
        pid = rng.choices(pids, weights=pops, k=1)[0]
        if pid in viewed:
            continue
        viewed.add(pid)

        product = catalog[pid]
        price = product["price"]
        rel = 1.0 if product["category_id"] in pref_cats else 0.0
        price_match = math.exp(-abs(price - target_price) / target_price)
        logit = -2.7 + 1.7 * rel + 1.1 * price_match + 0.7 * product["popularity"]
        p_click = sigmoid(logit)

        cursor += timedelta(seconds=rng.randint(2, 90))
        events.append(make_event("", "view", user_id, session_id, product, channel, 1, cursor))

        if rng.random() < p_click:
            cursor += timedelta(seconds=rng.randint(1, 30))
            events.append(make_event("", "click", user_id, session_id, product, channel, 1, cursor))

            p_cart = 0.36 + 0.14 * rel
            if rng.random() < p_cart:
                cursor += timedelta(seconds=rng.randint(1, 45))
                events.append(make_event("", "add_cart", user_id, session_id, product, channel, 1, cursor))

                p_order = 0.52 + 0.10 * rel
                if day_idx in cfg.CONVERSION_ANOMALIES:
                    p_order *= cfg.CONVERSION_ANOMALIES[day_idx]
                if rng.random() < p_order:
                    qty = rng.randint(1, 3)
                    cursor += timedelta(seconds=rng.randint(10, 120))
                    events.append(make_event("", "order", user_id, session_id, product, channel, qty, cursor))
                    if rng.random() < 0.82:
                        cursor += timedelta(seconds=rng.randint(10, 300))
                        events.append(make_event("", "pay", user_id, session_id, product, channel, qty, cursor))

        cursor += timedelta(seconds=rng.randint(5, 180))

    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="生成电商用户行为埋点事件")
    parser.add_argument("--users", type=int, default=8000)
    parser.add_argument("--products", type=int, default=800)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--base-sessions", type=int, default=330)
    parser.add_argument("--start", type=str, default=cfg.GEN_START_DATE)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--out", type=str, default=str(cfg.EVENTS_FILE))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    catalog = build_catalog(args.products, rng)
    users = build_users(args.users, rng)
    cat_products = build_category_index(catalog)

    user_ids = list(users.keys())
    user_weights = [users[u]["activity"] for u in user_ids]
    start_date = datetime.strptime(args.start, "%Y-%m-%d")

    all_events = []
    for day_idx in range(args.days):
        factor = daily_traffic_factor(day_idx, rng)
        n_sessions = max(1, int(round(args.base_sessions * factor)))
        day_date = start_date + timedelta(days=day_idx)
        for _ in range(n_sessions):
            user_id = rng.choices(user_ids, weights=user_weights, k=1)[0]
            all_events.extend(
                generate_session(user_id, users[user_id], catalog, cat_products, day_idx, day_date, rng)
            )

    all_events.sort(key=lambda e: e["ts"])
    for i, e in enumerate(all_events):
        e["event_id"] = f"e{i:09d}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for e in all_events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    type_counts = {}
    for e in all_events:
        type_counts[e["event_type"]] = type_counts.get(e["event_type"], 0) + 1
    print(f"written={len(all_events)} file={out_path}")
    print(f"type_counts={type_counts}")


if __name__ == "__main__":
    main()
