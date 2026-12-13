"""
Listwise-ранкер (ListNet-style softmax) для Colab.

Данные (загрузи в Colab вместе с этим файлом):
  train.parquet, val.parquet, test.parquet

Колонки фич: pop_score, pop_rank, pop_views, pop_msgs, vv, vc, fc,
             cov_score, cov_rank, user_wt, same_loc, n_sources
Метки: label (contact), label_view, label_fav.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FEATS = ["pop_score", "pop_rank", "pop_views", "pop_msgs", "vv", "vc", "fc",
         "cov_score", "cov_rank", "user_wt", "same_loc", "n_sources"]


class ListRanker(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_feat, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


def group_by_qid(df):
    """[(X, y)] — по одному списку кандидатов на запрос."""
    out = []
    for _, g in df.groupby("qid"):
        out.append((g[FEATS].values.astype("float32"), g["label"].values.astype("float32")))
    return out


def ndcg_at_10(df, model, mu, sd):
    model.eval()
    dcgs, n_rel = [], []
    with torch.no_grad():
        for qid, g in df.groupby("qid"):
            x = (g[FEATS].values - mu) / (sd + 1e-9)
            s = model(torch.from_numpy(x.astype("float32"))).numpy()
            order = np.argsort(-s)[:10]
            rel = g["label"].values
            n = int(rel.sum())
            if n == 0:
                continue
            dcg = sum(rel[order[i]] / np.log2(i + 2) for i in range(min(10, len(order))))
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(10, n)))
            dcgs.append(dcg / idcg)
            n_rel.append(n)
    return float(np.mean(dcgs)), len(dcgs)


def main():
    train = pd.read_parquet("train.parquet")
    val = pd.read_parquet("val.parquet")
    mu = train[FEATS].mean().values.astype("float32")
    sd = train[FEATS].std().values.astype("float32") + 1e-9

    groups = group_by_qid(train)
    print(f"train запросов: {len(groups)}")

    model = ListRanker(len(FEATS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    for epoch in range(10):
        model.train()
        tot, nq = 0.0, 0
        for X, y in groups:
            X = torch.from_numpy((X - mu) / sd)
            y = torch.from_numpy(y)
            s = model(X)  # scores по кандидатам запроса
            # listwise softmax: максимизируем softmax-вероятность позитивных
            logits = s - s.max()  # стабильность
            p = torch.exp(logits)
            denom = p.sum()
            loss = -torch.log((p * y).sum() / denom + 1e-12)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nq += 1
        print(f"epoch {epoch}: loss {tot / nq:.5f}")

    nd, n = ndcg_at_10(val, model, mu, sd)
    print(f"val NDCG@10 (listwise): {nd:.4f}  (запросов с таргетом: {n})")

    # предсказание test -> answer.csv + сырые скоры (для ансамбля)
    test = pd.read_parquet("test.parquet")
    model.eval()
    rows = []
    score_rows = []
    with torch.no_grad():
        for qid, g in test.groupby("qid"):
            x = (g[FEATS].values - mu) / (sd + 1e-9)
            s = model(torch.from_numpy(x.astype("float32"))).numpy()
            order = np.argsort(-s)[:10]
            items = g["c"].values[order]
            req = g["request_id"].values[0]
            rows.append((req, " ".join(map(str, items))))
            for c, sc in zip(g["c"].values, s):
                score_rows.append((qid, c, float(sc)))
    ans = pd.DataFrame(rows, columns=["request_id", "item_ids"])
    ans.to_csv("answer_listwise.csv", index=False)
    print("answer_listwise.csv сохранён, строк:", len(ans))

    # сырые скоры на val и test — нужны для ансамбля
    val_scores = []
    with torch.no_grad():
        for qid, g in val.groupby("qid"):
            x = (g[FEATS].values - mu) / (sd + 1e-9)
            s = model(torch.from_numpy(x.astype("float32"))).numpy()
            for c, sc in zip(g["c"].values, s):
                val_scores.append((qid, c, float(sc)))
    pd.DataFrame(val_scores, columns=["qid", "c", "score"]).to_parquet("val_scores_listwise.parquet")
    pd.DataFrame(score_rows, columns=["qid", "c", "score"]).to_parquet("test_scores_listwise.parquet")
    print("val_scores_listwise.parquet и test_scores_listwise.parquet сохранены (для ансамбля)")


if __name__ == "__main__":
    main()
