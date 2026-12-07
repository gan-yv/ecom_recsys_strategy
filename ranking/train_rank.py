"""M2 排序模型与离线评测：随机 / 热度 / 品类亲和 vs GBDT 精排。

采用时间切分（前 80% 训练、后 20% 测试），特征由 M1 按因果口径生成，无未来信息泄漏。
指标：AUC（点级判别）、NDCG@10 与 Hit@10（会话级排序质量）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
from feature_engineering.build_dataset import FEATURE_COLUMNS

K = 10


def session_metrics(df: pd.DataFrame) -> tuple[float, float]:
    """按会话计算 NDCG@10 与 Hit@10（是否命中任意点击/下单商品）。"""
    ndcg_list = []
    hit_list = []
    for _, g in df.groupby("session_id"):
        rels = g["rel"].values.astype(float)
        ideal = -np.sort(-rels)[:K]
        idcg = float(np.sum((2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))))
        ranked = g.sort_values("score", ascending=False)["rel"].values[:K].astype(float)
        dcg = float(np.sum((2 ** ranked - 1) / np.log2(np.arange(2, len(ranked) + 2))))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        hit = 1.0 if ranked.sum() > 0 else 0.0
        ndcg_list.append(ndcg)
        hit_list.append(hit)
    return float(np.mean(ndcg_list)), float(np.mean(hit_list))


def main() -> None:
    df = pd.read_csv(cfg.IMPRESSIONS_FILE)
    df = df.sort_values("ts").reset_index(drop=True)

    thr = df["ts"].quantile(0.8)
    train = df[df["ts"] <= thr]
    test = df[df["ts"] > thr]
    Xtr, ytr = train[FEATURE_COLUMNS], train["label"]
    Xte, yte = test[FEATURE_COLUMNS], test["label"]

    rng = np.random.default_rng(cfg.SEED)
    scores = {
        "random": rng.uniform(size=len(test)),
        "popularity": test["item_click_cnt"].values,
        "affinity": test["user_cat_ctr"].values,
    }

    gbdt = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        random_state=cfg.SEED,
    )
    gbdt.fit(Xtr, ytr)
    scores["gbdt"] = gbdt.predict_proba(Xte)[:, 1]

    results = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_sessions_test": int(test["session_id"].nunique()),
        "test_click_rate": round(float(yte.mean()), 4),
        "models": {},
    }

    for name, s in scores.items():
        auc = roc_auc_score(yte, s)
        tmp = test[["session_id", "rel"]].copy()
        tmp["score"] = s
        ndcg, hit = session_metrics(tmp)
        results["models"][name] = {
            "auc": round(float(auc), 4),
            "ndcg10": round(ndcg, 4),
            "hit10": round(hit, 4),
        }
        print(f"{name:12s} auc={auc:.4f} ndcg@10={ndcg:.4f} hit@10={hit:.4f}")

    importance = sorted(
        zip(FEATURE_COLUMNS, gbdt.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    results["top_features"] = [
        {"feature": f, "importance": round(float(v), 4)} for f, v in importance
    ]

    out = cfg.OUTPUTS_DIR / "ranking_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved={out}")


if __name__ == "__main__":
    main()
