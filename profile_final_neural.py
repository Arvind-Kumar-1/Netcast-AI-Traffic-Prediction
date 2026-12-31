"""Profile all frozen recurrent checkpoints with window-local transforms."""
from profile_final import (verify, torch, cesnet, inputs, OUT, HORIZONS, METHODS, KINDS,
                           SEEDS, Predictor, checkpoint, measured, check, online, np, pd,
                           decompose, transform)


def prepare(x, method):
    if method == "raw":
        z = x
    elif method == "haar":
        z = transform(x, method)
    elif method == "vmd":
        z, info = decompose(x)
        if not info["converged"].all():
            raise ValueError("VMD failed to converge")
    else:
        raise ValueError(method)
    return torch.tensor(z, dtype=torch.float32), torch.tensor(x[:, -1], dtype=torch.float32)


def shared_features(x, method):
    parts = [prepare(x[i:i+512], method) for i in range(0, len(x), 512)]
    return tuple(torch.cat(p) for p in zip(*parts))


def profile(h, x, method, ref):
    (features, last), prep_s, peak, growth = measured(lambda: shared_features(x, method))
    for kind in KINDS:
        for seed in SEEDS:
            key = f"{method}_{kind}_{seed}"
            path = checkpoint(h, key)
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = Predictor(kind, 1 if method == "raw" else 3)
            model.load_state_dict(state["weights"])
            model.eval()

            def predict(z, latest):
                return latest+state["scale"]*model((z-state["mean"])/state["std"])

            def batch():
                return torch.cat([predict(z, v) for z, v in
                                  zip(features.split(512), last.split(512))]).numpy()

            expected = ref[key].values
            timing = online(lambda b: predict(*prepare(b, method)).numpy(), x, expected, 128)
            pred, forward_s, rss, delta = measured(batch)
            yield dict(horizon=h, model=f"{method}_{kind}", repeat=seed, prep_s=prep_s,
                       forward_s=forward_s, batch_s=prep_s+forward_s,
                       prep_peak_mib=peak, prep_growth_mib=growth, forward_peak_mib=rss,
                       forward_growth_mib=delta, batch_diff=check(pred, expected),
                       file_bytes=path.stat().st_size, **timing)


@torch.inference_mode()
def main():
    verify()
    torch.set_num_threads(3)
    y = cesnet()
    results = []
    for h in HORIZONS:
        rows, ref = inputs(y, h)
        x = np.ascontiguousarray(rows.iloc[:, :-1].values)
        for m in METHODS:
            results.extend(profile(h, x, m, ref))
            pd.DataFrame(results).to_csv(OUT/"neural.csv", index=False)
            print(h, m, len(results), results[-1]["batch_s"], flush=True)


if __name__ == "__main__":
    main()
