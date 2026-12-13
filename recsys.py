import argparse
import gc
import math
from pathlib import Path

import polars as pl

H = 3600 * 10**6
D = 24 * H
DATA = Path("public_dataset")
ART = Path("artifacts")
W = {"view": 1.0, "favorite": 4.0, "first_text_message": 10.0}
HALF = 7.0
LAM = 0.5 ** (1.0 / HALF)
FEATS = ["pop_score", "pop_rank", "pop_views", "pop_msgs", "vv", "vc", "fc",
         "cov_score", "cov_rank", "user_wt", "same_loc", "n_sources"]
KEY = ["qid", "user_id", "anchor_item_id", "anchor_time"]


def hist():
    return pl.scan_parquet(DATA / "history.parquet")


def cat():
    return pl.read_parquet(DATA / "catalog.parquet").select("item_id", "microcat_id", "region_id", "location_id")


def pop(cutoff):
    t = float(cutoff)
    return (
        hist()
        .filter(pl.col("event_time_offset_us") < t)
        .with_columns(
            pl.col("event_type").replace_strict(W, default=0.0).alias("w"),
            ((t - pl.col("event_time_offset_us")) / D).alias("age"),
        )
        .with_columns(
            (pl.col("w") * LAM ** pl.col("age")).alias("c"),
            (LAM ** pl.col("age")).alias("decay"),
        )
        .group_by("item_id")
        .agg(
            pl.col("c").sum().cast(pl.Float32).alias("score"),
            pl.col("decay").filter(pl.col("event_type") == "view").sum().cast(pl.Float32).alias("views"),
            pl.col("decay").filter(pl.col("event_type") == "first_text_message").sum().cast(pl.Float32).alias("msgs"),
        )
        .collect(engine="streaming")
    )


def vv(cutoff):
    g = (
        hist()
        .filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") < float(cutoff)))
        .select("user_id", "microcat_id", "item_id", "event_time_offset_us")
        .group_by(["user_id", "microcat_id"], maintain_order=True)
        .agg(pl.col("item_id").sort_by("event_time_offset_us").alias("items"))
        .filter(pl.col("items").list.len() >= 2)
    )
    p = g.with_columns(
        pl.col("items").list.slice(0, pl.col("items").list.len() - 1).alias("a"),
        pl.col("items").list.slice(1, pl.col("items").list.len() - 1).alias("b"),
    ).explode("a", "b").select(pl.col("a").alias("a"), pl.col("b").alias("c"))
    return p.group_by(["a", "c"]).len().rename({"len": "vv"}).collect(engine="streaming")


def asof_pairs(cutoff, etype):
    t = float(cutoff)
    right = (
        hist()
        .filter((pl.col("event_type") == etype) & (pl.col("event_time_offset_us") < t))
        .select("user_id", "item_id", "event_time_offset_us")
        .collect(engine="streaming")
    ).sort(["user_id", "event_time_offset_us"])
    msg = (
        hist()
        .filter((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") < t))
        .select("user_id", "item_id", "event_time_offset_us")
        .collect(engine="streaming")
    ).sort(["user_id", "event_time_offset_us"])
    j = msg.join_asof(right, by="user_id", left_on="event_time_offset_us", right_on="event_time_offset_us", strategy="backward")
    j = j.filter(pl.col("item_id_right").is_not_null())
    p = j.select(pl.col("item_id_right").alias("a"), pl.col("item_id").alias("c"))
    del right, msg, j
    gc.collect()
    return p.group_by(["a", "c"]).len()


def i2i(cutoff):
    v = vv(cutoff)
    c1 = asof_pairs(cutoff, "view").rename({"len": "vc"})
    c2 = asof_pairs(cutoff, "favorite").rename({"len": "fc"})
    out = v.join(c1, on=["a", "c"], how="full", coalesce=True).join(c2, on=["a", "c"], how="full", coalesce=True)
    for col in ("vv", "vc", "fc"):
        out = out.with_columns(pl.col(col).fill_null(0).cast(pl.UInt32))
    out = out.with_columns((pl.col("vv") * 1 + pl.col("vc") * 5 + pl.col("fc") * 3).cast(pl.Float32).alias("score"))
    cm = cat().select("item_id", "microcat_id", "region_id")
    out = out.join(cm.rename({"item_id": "c", "microcat_id": "c_mc", "region_id": "c_reg"}), on="c", how="inner")
    del v, c1, c2
    gc.collect()
    return out


def uh(cutoff, m=15):
    t = float(cutoff)
    return (
        hist()
        .filter((pl.col("event_type").is_in(["view", "favorite"])) & (pl.col("event_time_offset_us") < t))
        .with_columns(
            pl.col("event_type").replace_strict({"view": 1.0, "favorite": 4.0}, default=1.0).alias("w"),
            ((t - pl.col("event_time_offset_us")) / D).alias("age"),
        )
        .with_columns((pl.col("w") * LAM ** pl.col("age")).alias("wt"))
        .group_by(["user_id", "item_id"]).agg(pl.col("wt").max().alias("wt"))
        .sort("wt", descending=True)
        .group_by("user_id", maintain_order=True).agg(pl.all().head(m))
        .explode(pl.all().exclude("user_id"))
        .select("user_id", "item_id", "wt")
        .collect(engine="streaming")
    )


def contacted(cutoff):
    return (
        hist()
        .filter((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") < float(cutoff)))
        .select("user_id", "item_id").unique().collect(engine="streaming")
    )


def top_n(cutoff, k=80):
    dst = ART / f"i2i_top_{cutoff}.parquet"
    if dst.exists():
        return
    (pl.scan_parquet(ART / f"i2i_{cutoff}.parquet")
     .sort(["a", "score"], descending=[False, True])
     .group_by("a", maintain_order=True).head(k)
     .sink_parquet(dst))


def pool(pop_df, cat_df, p=30):
    return (
        cat_df.join(pop_df, on="item_id", how="left")
        .with_columns(pl.col("score").fill_null(0.0))
        .sort("score", descending=True)
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .agg(pl.col("item_id").head(p), pl.col("score").head(p))
        .explode("item_id", "score")
        .with_columns(pl.col("score").rank("ordinal", descending=True).over(["microcat_id", "region_id"]).alias("pop_rank"))
        .select("microcat_id", "region_id", "item_id", "score", "pop_rank")
    )


def feats(queries, cat_df, pop_df, pool_df, i2i_df, uh_df, ct_df, max_cands=60):
    am = cat_df.select("item_id", "microcat_id", "region_id", "location_id").rename(
        {"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg", "location_id": "a_loc"})
    anchors = queries.join(am, on="anchor_item_id", how="left")

    popc = (
        anchors.join(pool_df, left_on=["a_mc", "a_reg"], right_on=["microcat_id", "region_id"], how="inner")
        .select(KEY + ["a_mc", "a_reg", "a_loc", pl.col("item_id").alias("c"),
                       pl.col("score").alias("pop_score"), pl.col("pop_rank"),
                       pl.lit(None, dtype=pl.UInt32).alias("vv"),
                       pl.lit(None, dtype=pl.UInt32).alias("vc"),
                       pl.lit(None, dtype=pl.UInt32).alias("fc"),
                       pl.lit(None, dtype=pl.Float32).alias("cov_score"),
                       pl.lit(None, dtype=pl.UInt32).alias("cov_rank"),
                       pl.lit(None, dtype=pl.Float32).alias("user_wt")])
        .with_columns(pl.lit(1, dtype=pl.UInt8).alias("src"))
    )
    cov = (
        anchors.join(i2i_df, left_on="anchor_item_id", right_on="a", how="inner")
        .filter((pl.col("c_mc") == pl.col("a_mc")) & (pl.col("c_reg") == pl.col("a_reg")))
        .sort(KEY + ["score"], descending=[False, False, False, False, True])
        .with_columns(pl.col("score").rank("ordinal", descending=True).over(KEY).alias("cov_rank"))
        .select(KEY + ["a_mc", "a_reg", "a_loc", "c",
                       pl.lit(None, dtype=pl.Float32).alias("pop_score"),
                       pl.lit(None, dtype=pl.UInt32).alias("pop_rank"),
                       "vv", "vc", "fc", pl.col("score").alias("cov_score"), "cov_rank",
                       pl.lit(None, dtype=pl.Float32).alias("user_wt")])
        .with_columns(pl.lit(2, dtype=pl.UInt8).alias("src"))
    )
    hm = cat_df.select("item_id", "microcat_id", "region_id").rename({"microcat_id": "h_mc", "region_id": "h_reg"})
    per = (
        anchors.join(uh_df, on="user_id", how="inner")
        .join(hm, on="item_id", how="inner")
        .filter((pl.col("h_mc") == pl.col("a_mc")) & (pl.col("h_reg") == pl.col("a_reg")))
        .select(KEY + ["a_mc", "a_reg", "a_loc", pl.col("item_id").alias("c"),
                       pl.lit(None, dtype=pl.Float32).alias("pop_score"),
                       pl.lit(None, dtype=pl.UInt32).alias("pop_rank"),
                       pl.lit(None, dtype=pl.UInt32).alias("vv"),
                       pl.lit(None, dtype=pl.UInt32).alias("vc"),
                       pl.lit(None, dtype=pl.UInt32).alias("fc"),
                       pl.lit(None, dtype=pl.Float32).alias("cov_score"),
                       pl.lit(None, dtype=pl.UInt32).alias("cov_rank"),
                       pl.col("wt").cast(pl.Float32).alias("user_wt")])
        .with_columns(pl.lit(3, dtype=pl.UInt8).alias("src"))
    )

    cand = pl.concat([popc, cov, per], how="vertical")
    cand = cand.filter(pl.col("c") != pl.col("anchor_item_id"))
    cand = cand.join(ct_df.rename({"item_id": "c"}), on=["user_id", "c"], how="anti")

    gk = KEY + ["a_mc", "a_reg", "a_loc", "c"]
    feat = cand.group_by(gk).agg(
        pl.col("pop_score").max().alias("pop_score"),
        pl.col("pop_rank").max().alias("pop_rank"),
        pl.col("vv").max().alias("vv"),
        pl.col("vc").max().alias("vc"),
        pl.col("fc").max().alias("fc"),
        pl.col("cov_score").max().alias("cov_score"),
        pl.col("cov_rank").max().alias("cov_rank"),
        pl.col("user_wt").max().alias("user_wt"),
        pl.col("src").n_unique().alias("n_sources"),
    ).with_columns(
        pl.col("pop_score").fill_null(0.0),
        pl.col("pop_rank").fill_null(999),
        pl.col("vv").fill_null(0).cast(pl.UInt32),
        pl.col("vc").fill_null(0).cast(pl.UInt32),
        pl.col("fc").fill_null(0).cast(pl.UInt32),
        pl.col("cov_score").fill_null(0.0),
        pl.col("cov_rank").fill_null(999),
        pl.col("user_wt").fill_null(0.0),
    )

    cloc = cat_df.select("item_id", "location_id").rename({"item_id": "c", "location_id": "c_loc"})
    feat = feat.join(cloc, on="c", how="left")
    feat = feat.with_columns((pl.col("c_loc") == pl.col("a_loc")).cast(pl.UInt8).alias("same_loc"))

    pit = pop_df.select("item_id", "views", "msgs").rename({"item_id": "c", "views": "pop_views", "msgs": "pop_msgs"})
    feat = feat.join(pit, on="c", how="left").with_columns(
        pl.col("pop_views").fill_null(0.0).cast(pl.Float32),
        pl.col("pop_msgs").fill_null(0.0).cast(pl.Float32),
    )

    feat = (
        feat.sort(KEY + ["cov_score", "pop_score"], descending=[False, False, False, False, True, True])
        .group_by(KEY, maintain_order=True).head(max_cands)
    )
    return feat


def labels(feat, future):
    key = ["qid", "user_id", "anchor_item_id", "anchor_time", "c"]
    j = feat.select(key).join(future.rename({"item_id": "c", "event_time_offset_us": "t"}), on=["user_id", "c"], how="left")
    j = j.with_columns(((pl.col("t") >= pl.col("anchor_time")) & (pl.col("t") < pl.col("anchor_time") + D)).alias("win"))
    lab = j.group_by(key).agg(
        (pl.col("win") & (pl.col("event_type") == "first_text_message")).any().cast(pl.Int8).alias("label"),
        (pl.col("win") & (pl.col("event_type") == "view")).any().cast(pl.Int8).alias("label_view"),
        (pl.col("win") & (pl.col("event_type") == "favorite")).any().cast(pl.Int8).alias("label_fav"),
    )
    return feat.join(lab, on=key, how="left").with_columns(
        pl.col("label").fill_null(0).cast(pl.Int8),
        pl.col("label_view").fill_null(0).cast(pl.Int8),
        pl.col("label_fav").fill_null(0).cast(pl.Int8),
    )


def truth(queries, cat_df, msg):
    am = cat_df.select("item_id", "microcat_id", "region_id").rename({"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg"})
    cm = cat_df.select("item_id", "microcat_id", "region_id").rename({"item_id": "c", "microcat_id": "c_mc", "region_id": "c_reg"})
    a = queries.join(am, on="anchor_item_id", how="left")
    return (
        a.join(msg.rename({"item_id": "c", "event_time_offset_us": "t"}), on="user_id", how="inner")
        .filter((pl.col("t") >= pl.col("anchor_time")) & (pl.col("t") < pl.col("anchor_time") + D))
        .filter(pl.col("c") != pl.col("anchor_item_id"))
        .join(cm, on="c", how="inner")
        .filter((pl.col("a_mc") == pl.col("c_mc")) & (pl.col("a_reg") == pl.col("c_reg")))
        .select("qid", "c").unique()
    )


def ndcg10(top10, t):
    n_rel = t.group_by("qid").len().rename({"len": "n_rel"})
    dcg = (top10.join(t, on=["qid", "c"], how="inner").group_by("qid")
           .agg((1.0 / (pl.col("pos") + 1).log(2)).sum().alias("dcg")))
    g = n_rel.join(dcg, on="qid", how="left").with_columns(pl.col("dcg").fill_null(0.0))
    g = g.with_columns(pl.min_horizontal(pl.col("n_rel"), pl.lit(10)).alias("k"))
    idcg_tab = pl.DataFrame({"n": list(range(1, 11)),
                             "idcg": [sum(1.0 / math.log2(i + 1) for i in range(1, k + 1)) for k in range(1, 11)]})
    g = g.join(idcg_tab, left_on="k", right_on="n", how="left")
    g = g.with_columns((pl.col("dcg") / pl.col("idcg")).alias("ndcg"))
    return g["ndcg"].fill_null(0.0).mean()


def build(cutoff):
    ART.mkdir(exist_ok=True)
    c = int(cutoff)
    pop(c).write_parquet(ART / f"pop_{c}.parquet")
    i2i(c).write_parquet(ART / f"i2i_{c}.parquet")
    uh(c).write_parquet(ART / f"userhist_{c}.parquet")
    contacted(c).write_parquet(ART / f"contacted_{c}.parquet")


def train():
    t_train = -5 * D
    t_val = -2 * D
    c = cat()
    msg = (hist().filter(pl.col("event_type") == "first_text_message").select("user_id", "item_id", "event_time_offset_us").collect(engine="streaming"))
    future = (hist().filter((pl.col("event_time_offset_us") >= t_train) & (pl.col("event_type").is_in(["view", "favorite", "first_text_message"])))
              .select("user_id", "item_id", "event_type", "event_time_offset_us").collect(engine="streaming"))

    def queries_for(a, b, n=None):
        q = (hist().filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") >= a) & (pl.col("event_time_offset_us") < b))
             .select("user_id", pl.col("item_id").alias("anchor_item_id"), pl.col("event_time_offset_us").alias("anchor_time"))
             .unique().collect(engine="streaming"))
        if n is not None:
            q = q.sample(n, seed=0)
        return q.with_row_index("qid")

    def load(c):
        top_n(c)
        return (pl.read_parquet(ART / f"pop_{c}.parquet"),
                pl.read_parquet(ART / f"i2i_top_{c}.parquet"),
                pl.read_parquet(ART / f"userhist_{c}.parquet"),
                pl.read_parquet(ART / f"contacted_{c}.parquet"))

    p, i2, u, ct = load(t_val)
    pl_d = pool(p, c)
    vq = queries_for(t_val, t_val + D, n=300_000)
    vp = []
    for i in range(0, vq.height, 50_000):
        vp.append(feats(vq.slice(i, 50_000), c, p, pl_d, i2, u, ct))
        gc.collect()
    labels(pl.concat(vp).sort("qid"), future).write_parquet(ART / "val_feat.parquet")
    vq.write_parquet(ART / "val_q.parquet")
    del vp, p, i2, u, ct, pl_d
    gc.collect()

    p, i2, u, ct = load(t_train)
    pl_d = pool(p, c)
    tq = queries_for(t_train, t_train + 2 * D, n=400_000)
    parts = []
    for i in range(0, tq.height, 25_000):
        q = tq.slice(i, 25_000)
        f = labels(feats(q, c, p, pl_d, i2, u, ct, max_cands=80), future)
        pos = f.filter(pl.col("label") > 0)
        neg = f.filter(pl.col("label") == 0).sample(f.height // 4 + 1, seed=i)
        parts.append(pl.concat([pos, neg]))
        gc.collect()
    pl.concat(parts).sort("qid").write_parquet(ART / "train_feat.parquet")
    del parts, p, i2, u, ct, pl_d
    gc.collect()


def infer():
    import lightgbm as lgb
    c = cat()
    p = pl.read_parquet(ART / "pop_0.parquet")
    top_n(0)
    i2 = pl.read_parquet(ART / "i2i_top_0.parquet")
    u = pl.read_parquet(ART / "userhist_0.parquet")
    ct = pl.read_parquet(ART / "contacted_0.parquet")
    pl_d = pool(p, c)
    req = pl.read_parquet(DATA / "requests.parquet").rename({"anchor_view_offset_us": "anchor_time"}).with_row_index("qid")
    q = req.select("qid", "user_id", "anchor_item_id", "anchor_time")
    feat = feats(q, c, p, pl_d, i2, u, ct, max_cands=120)
    X = feat.select(FEATS).cast(pl.Float32).to_numpy()
    r = lgb.Booster(model_file="artifacts/ranker_best.txt")
    feat = feat.with_columns(pl.Series("score", r.predict(X)))
    top = (feat.sort(["qid", "score"], descending=[False, True]).group_by("qid", maintain_order=True)
           .agg(pl.col("c").head(10))
           .with_columns(pl.col("c").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids"))
           .select("qid", "item_ids"))
    ans = (req.select("request_id", "qid").join(top, on="qid", how="left")
           .with_columns(pl.col("item_ids").fill_null("")).select("request_id", "item_ids").sort("request_id"))
    ans.write_csv("answer.csv", include_header=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "train", "infer"])
    ap.add_argument("--cutoff", type=float, default=0.0)
    a = ap.parse_args()
    if a.stage == "build":
        build(a.cutoff)
    elif a.stage == "train":
        train()
    elif a.stage == "infer":
        infer()
