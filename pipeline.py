import collections
import gc
import sys
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb
from catboost import CatBoostRanker, Pool

sys.path.insert(0, str(Path("src")))
import recsys
from recsys import FEATS, D

CUTS = [0, -5 * D, -2 * D]


def export_colab():
    c = recsys.cat()
    tr = pl.read_parquet("artifacts/train_feat.parquet")
    va = pl.read_parquet("artifacts/val_feat.parquet")
    pos = va.filter(pl.col("label") > 0).select("qid").unique()
    va = va.join(pos, on="qid", how="inner")
    cols = ["qid", "c"] + FEATS + ["label", "label_view", "label_fav"]
    tr.select(cols).write_parquet("colab/train.parquet")
    va.select(cols).write_parquet("colab/val.parquet")

    pop = pl.read_parquet("artifacts/pop_0.parquet")
    recsys.top_n(0)
    i2 = pl.read_parquet("artifacts/i2i_top_0.parquet")
    uh = pl.read_parquet("artifacts/userhist_0.parquet")
    ct = pl.read_parquet("artifacts/contacted_0.parquet")
    pl_d = recsys.pool(pop, c)
    req = pl.read_parquet("public_dataset/requests.parquet").rename({"anchor_view_offset_us": "anchor_time"}).with_row_index("qid")
    q = req.select("qid", "user_id", "anchor_item_id", "anchor_time")
    feat = recsys.feats(q, c, pop, pl_d, i2, uh, ct, max_cands=120)
    feat.select(["qid", "c"] + FEATS).join(req.select("qid", "request_id"), on="qid", how="left").write_parquet("colab/test.parquet")


def train_lgb():
    tr = pl.read_parquet("artifacts/train_feat.parquet").sort("qid")
    va = pl.read_parquet("artifacts/val_feat.parquet").sort("qid")
    X = tr.select(FEATS).cast(pl.Float32).to_numpy()
    y = tr["label"].to_numpy()
    g = tr.group_by("qid").len().sort("qid")["len"].to_numpy()
    Xv = va.select(FEATS).cast(pl.Float32).to_numpy()
    yv = va["label"].to_numpy()
    gv = va.group_by("qid").len().sort("qid")["len"].to_numpy()
    m = lgb.LGBMRanker(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
                       learning_rate=0.05, num_leaves=63, n_estimators=500,
                       min_child_samples=20, subsample=0.8, colsample_bytree=0.8, verbosity=-1)
    m.fit(X, y, group=g, eval_set=[(Xv, yv)], eval_group=[gv], callbacks=[lgb.early_stopping(30)])
    m.booster_.save_model("artifacts/ranker_best.txt")


def ensemble():
    tr = pl.read_parquet("artifacts/train_feat.parquet").sort("qid")
    val = pl.read_parquet("colab/val.parquet")
    test = pl.read_parquet("colab/test.parquet")
    Xv = val.select(FEATS).cast(pl.Float32).to_numpy()
    Xt = test.select(FEATS).cast(pl.Float32).to_numpy()
    lgbm = lgb.Booster(model_file="artifacts/ranker_best.txt")
    sl_v = lgbm.predict(Xv)
    sl_t = lgbm.predict(Xt)
    cb = CatBoostRanker(loss_function="YetiRank", iterations=500, learning_rate=0.05, depth=8, verbose=False)
    cb.fit(Pool(tr.select(FEATS).cast(pl.Float32).to_numpy(), label=tr["label"].to_numpy(), group_id=tr["qid"].to_numpy()))
    sc_v = cb.predict(Pool(Xv, group_id=val["qid"].to_numpy()))
    sc_t = cb.predict(Pool(Xt, group_id=test["qid"].to_numpy()))
    val = val.join(pl.read_parquet("colab/val_scores_listwise.parquet").rename({"score": "ls"}), on=["qid", "c"], how="left")
    test = test.join(pl.read_parquet("colab/test_scores_listwise.parquet").rename({"score": "ls"}), on=["qid", "c"], how="left")
    val = val.with_columns(pl.Series("lgb", sl_v.astype("float64")), pl.Series("cb", sc_v.astype("float64")))
    test = test.with_columns(pl.Series("lgb", sl_t.astype("float64")), pl.Series("cb", sc_t.astype("float64")))
    for col in ("lgb", "cb", "ls"):
        val = val.with_columns((pl.col(col).rank("ordinal", descending=True).over("qid") / pl.len().over("qid")).alias(f"n_{col}"))
        test = test.with_columns((pl.col(col).rank("ordinal", descending=True).over("qid") / pl.len().over("qid")).alias(f"n_{col}"))

    def ndcg(df, col):
        qids = df["qid"].to_numpy()
        sc = df[col].to_numpy()
        rel = df["label"].to_numpy()
        dq = collections.defaultdict(list)
        for i in range(len(qids)):
            dq[qids[i]].append(i)
        nd = []
        for qid, idxs in dq.items():
            idxs = np.array(idxs)
            s = sc[idxs]
            r = rel[idxs]
            n = int(r.sum())
            if n == 0:
                continue
            order = np.argsort(s)[:10]
            dcg = sum(r[order[i]] / np.log2(i + 2) for i in range(min(10, len(order))))
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(10, n)))
            nd.append(dcg / idcg)
        return float(np.mean(nd))

    best = (None, -1.0)
    for wl in (0.3, 0.5, 1.0):
        for wc in (0.0, 0.3, 0.5):
            for ws in (0.0, 0.3, 0.5, 1.0):
                if wl + wc + ws == 0:
                    continue
                val = val.with_columns((wl * pl.col("n_lgb") + wc * pl.col("n_cb") + ws * pl.col("n_ls")).alias("blend"))
                m = ndcg(val, "blend")
                if m > best[1]:
                    best = ((wl, wc, ws), m)
    wl, wc, ws = best[0]
    test = test.with_columns((wl * pl.col("n_lgb") + wc * pl.col("n_cb") + ws * pl.col("n_ls")).alias("blend"))
    top = (test.sort(["qid", "blend"]).group_by("qid", maintain_order=True)
           .agg(pl.col("c").head(10))
           .with_columns(pl.col("c").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"))
           .select("qid", "item_ids"))
    req = test.select("qid", "request_id").unique()
    ans = req.join(top, on="qid", how="left").with_columns(pl.col("item_ids").fill_null("")).select("request_id", "item_ids").sort("request_id")
    ans.write_csv("answer.csv", include_header=True)


def main():
    for c in CUTS:
        recsys.build(c)
    recsys.train()
    export_colab()
    train_lgb()
    ensemble()
    print("answer.csv готов")


if __name__ == "__main__":
    main()
