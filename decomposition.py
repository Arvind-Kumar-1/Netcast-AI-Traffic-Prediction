"""Each row is one complete observed history. No state passes between rows."""
import numpy as np


def transform(x, method):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 60 or not np.isfinite(x).all():
        raise ValueError("Expected finite rows of 60 readings")
    if method == "haar":
        # Reconstructed Haar DWT bands A2, D2, D1 (no boundary padding).
        a1 = np.repeat(x.reshape(-1, 30, 2).mean(-1), 2, axis=1)
        a2 = np.repeat(a1.reshape(-1, 15, 4).mean(-1), 4, axis=1)
        return np.stack([a2, a1-a2, x-a1], axis=-1)
    if method != "vmd":
        raise ValueError(method)
    return vmd(x)


def vmd(x, sweeps=25):
    # Mirrored VMD, K=3, alpha=2000, tau=0, first center fixed at DC.
    # The one-sided spectrum enforces real synthesis via irfft.
    padded = np.pad(x, ((0, 0), (30, 30)), mode="symmetric")
    spectrum = np.fft.rfft(padded, axis=1)
    freq = np.fft.rfftfreq(120)
    modes = np.zeros((3, *spectrum.shape), dtype=complex)
    centers = np.tile(np.arange(3)/6, (len(x), 1))
    residual = spectrum.copy()
    for _ in range(sweeps):
        for k in range(3):
            residual += modes[k]
            modes[k] = residual / (1 + 2000*(freq-centers[:, k, None])**2)
            residual -= modes[k]
            if k:
                power = np.abs(modes[k])**2
                mass = power.sum(axis=1)
                np.divide((power*freq).sum(axis=1), mass, out=centers[:, k],
                          where=mass > 1e-20)
    bands = np.fft.irfft(modes, axis=-1)[:, :, 30:90].transpose(1, 2, 0)
    return np.take_along_axis(bands, centers.argsort(axis=1)[:, None, :], axis=2)
