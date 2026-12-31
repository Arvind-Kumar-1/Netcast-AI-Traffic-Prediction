"""Direct residual forecasting using one recurrent layer."""
from pathlib import Path
import time
import torch
from torch import nn
import pandas as pd
from baseline import cesnet, scores
from compare import split_windows

OUT = Path("experiments/cesnet/models_15min")
SEEDS = range(41, 46)


class Predictor(nn.Module):
    def __init__(self, kind, channels=1):
        super().__init__()
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind](channels, 12, batch_first=True)
        self.head = nn.Linear(12, 1)

    def forward(self, x):
        sequence, _ = self.rnn(x.unsqueeze(-1) if x.ndim == 2 else x)
        return self.head(sequence[:, -1]).squeeze(-1)


def fit(train, val, kind, seed):
    torch.manual_seed(seed)
    start = time.perf_counter()
    model = Predictor(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=.005)
    x = torch.tensor(train.iloc[:, :-1].values, dtype=torch.float32)
    mean, std = x.mean(), x.std()
    target = (torch.tensor(train.target.values, dtype=torch.float32)-x[:, -1])/std
    x = (x-mean)/std
    for _ in range(3):
        for idx in torch.randperm(len(x)).split(512):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[idx]), target[idx])
            loss.backward()
            optimizer.step()
    elapsed = time.perf_counter()-start
    model.eval()
    with torch.no_grad():
        v = torch.tensor(val.iloc[:, :-1].values, dtype=torch.float32)
        pred = torch.cat([b[:, -1]+std*model((b-mean)/std) for b in v.split(512)])
    torch.save(dict(weights=model.state_dict(), mean=mean, std=std, kind=kind,
                    seed=seed), OUT/f"{kind}_{seed}.pt")
    return pred.numpy(), elapsed


if __name__ == "__main__":
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = split_windows(cesnet())
    print(len(train), len(val), flush=True)
    for seed in SEEDS:
        for kind in ["lstm", "gru"]:
            pred, seconds = fit(train, val, kind, seed)
            print(kind, seed, round(seconds, 2), scores(val.target.values, pred), flush=True)
            pd.Series(pred.astype(float), index=val.index, name=f"{kind}_{seed}").to_csv(
                OUT/f"{kind}_{seed}.csv", index_label="target_time")
