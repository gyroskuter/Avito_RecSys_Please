import numpy as np
import pandas as pd
import torch
import torch.nn as nn

FEATS = ["pop_score", "pop_rank", "pop_views", "pop_msgs", "vv", "vc", "fc",
         "cov_score", "cov_rank", "user_wt", "same_loc", "n_sources"]


class Ranker(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def groups(df):
    out = []
    for _, g in df.groupby("qid"):
        out.append((g[FEATS].values.astype("float32"), g["label"].values.astype("float32")))
    return out


def ndcg10(df, model, mu, sd):
    model.eval()
    res = []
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
            res.append(dcg / idcg)
    return float(np.mean(res)), len(res)


def train():
    tr = pd.read_parquet("train.parquet")
    va = pd.read_parquet("val.parquet")
    mu = tr[FEATS].mean().values.astype("float32")
    sd = tr[FEATS].std().values.astype("float32") + 1e-9

    gs = groups(tr)
    model = Ranker(len(FEATS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    for epoch in range(10):
        model.train()
        tot = 0.0
        for X, y in gs:
            X = torch.from_numpy((X - mu) / sd)
            y = torch.from_numpy(y)
            s = model(X)
            p = torch.exp(s - s.max())
            loss = -torch.log((p * y).sum() / p.sum() + 1e-12)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"epoch {epoch}: loss {tot / len(gs):.5f}")

    nd, n = ndcg10(va, model, mu, sd)
    print(f"val NDCG@10: {nd:.4f} (запросов с таргетом: {n})")

    te = pd.read_parquet("test.parquet")
    model.eval()
    rows = []
    with torch.no_grad():
        for qid, g in te.groupby("qid"):
            x = (g[FEATS].values - mu) / (sd + 1e-9)
            s = model(torch.from_numpy(x.astype("float32"))).numpy()
            order = np.argsort(-s)[:10]
            items = g["c"].values[order]
            rows.append((g["request_id"].values[0], " ".join(map(str, items))))
    ans = pd.DataFrame(rows, columns=["request_id", "item_ids"])
    ans.to_csv("answer.csv", index=False)
    print("answer.csv сохранён")


if __name__ == "__main__":
    train()
