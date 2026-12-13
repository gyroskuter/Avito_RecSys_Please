import collections
import numpy as np
import polars as pl
import lightgbm as lgb
from catboost import CatBoostRanker, Pool

from recsys import FEATS

train = pl.read_parquet("artifacts/train_feat.parquet").sort("qid")
val = pl.read_parquet("colab/val.parquet")
test = pl.read_parquet("colab/test.parquet")

Xv = val.select(FEATS).cast(pl.Float32).to_numpy()
Xt = test.select(FEATS).cast(pl.Float32).to_numpy()

lgbm = lgb.Booster(model_file="artifacts/ranker_best.txt")
sl_v = lgbm.predict(Xv)
sl_t = lgbm.predict(Xt)

cb = CatBoostRanker(loss_function="YetiRank", iterations=500, learning_rate=0.05, depth=8, verbose=False)
cb.fit(Pool(train.select(FEATS).cast(pl.Float32).to_numpy(), label=train["label"].to_numpy(), group_id=train["qid"].to_numpy()))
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
print("best:", best)

wl, wc, ws = best[0]
test = test.with_columns((wl * pl.col("n_lgb") + wc * pl.col("n_cb") + ws * pl.col("n_ls")).alias("blend"))
top = (test.sort(["qid", "blend"]).group_by("qid", maintain_order=True)
       .agg(pl.col("c").head(10))
       .with_columns(pl.col("c").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"))
       .select("qid", "item_ids"))
req = test.select("qid", "request_id").unique()
ans = req.join(top, on="qid", how="left").with_columns(pl.col("item_ids").fill_null("")).select("request_id", "item_ids").sort("request_id")
ans.write_csv("answer.csv", include_header=True)
print("строк:", ans.height)
