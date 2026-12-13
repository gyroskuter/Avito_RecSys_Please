import polars as pl

W = {"view": 1.0, "favorite": 4.0, "first_text_message": 10.0}


def main():
    cat = pl.read_parquet("public_dataset/catalog.parquet").select("item_id", "microcat_id", "region_id")
    req = pl.read_parquet("public_dataset/requests.parquet")
    hist = pl.scan_parquet("public_dataset/history.parquet")

    pop = (
        hist.with_columns(pl.col("event_type").replace_strict(W, default=0.0).alias("w"))
        .group_by("item_id").agg(pl.col("w").sum().alias("score"))
        .collect(engine="streaming")
    )

    pool = (
        cat.join(pop, on="item_id", how="left").with_columns(pl.col("score").fill_null(0.0))
        .sort("score", descending=True)
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .agg(pl.col("item_id").head(10))
        .explode("item_id")
        .select("microcat_id", "region_id", "item_id")
    )

    seen = (hist.filter(pl.col("event_type") == "first_text_message")
            .select("user_id", "item_id").unique().collect(engine="streaming"))

    anchors = req.join(cat.rename({"item_id": "anchor_item_id"}), on="anchor_item_id", how="left")
    cand = (
        anchors.join(pool, on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(seen.rename({"item_id": "item_id"}), on=["user_id", "item_id"], how="anti")
        .sort("score", descending=True)
        .group_by("request_id", maintain_order=True).head(10)
        .agg(pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids"))
    )
    out = req.select("request_id").join(cand, on="request_id", how="left").with_columns(pl.col("item_ids").fill_null(""))
    out.write_csv("answer.csv", include_header=True)


if __name__ == "__main__":
    main()
