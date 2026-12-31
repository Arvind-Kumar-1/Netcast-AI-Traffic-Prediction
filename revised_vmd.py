"""RMS-normalized, window-local VMD with a separate stopping test per row."""
import numpy as np

CONFIG = dict(alpha=2000., modes=3, tau=0., dc=True, tolerance=1e-10,
              max_iterations=2000, normalization="window RMS", version=1)


def decompose(x, tolerance=CONFIG["tolerance"], max_iterations=CONFIG["max_iterations"]):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 60 or not np.isfinite(x).all():
        raise ValueError("Expected finite rows of 60 readings")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid convergence settings")
    scale = np.sqrt(np.mean(x*x, axis=1))
    scale = np.where(scale > 0, scale, 1.)
    padded = np.pad(x/scale[:, None], ((0,0),(30,30)), mode="symmetric")
    spectrum = np.fft.rfft(padded)
    # Match the reference's positive-frequency half-open interval [0, 0.5).
    spectrum[:, -1] = 0
    freq = np.fft.rfftfreq(120)
    modes = np.zeros((len(x),3,len(freq)), dtype=complex)
    centers = np.tile(np.arange(3)/6, (len(x),1))
    iterations = np.zeros(len(x),dtype=int)
    updates = np.full(len(x),np.inf)
    active = np.ones(len(x),dtype=bool)
    for step in range(1,max_iterations+1):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        old = modes[idx].copy()
        current = old.copy()
        residual = spectrum[idx]-current.sum(axis=1)
        for k in range(3):
            residual += current[:,k]
            current[:,k] = residual/(1+2000*(freq-centers[idx,k,None])**2)
            residual -= current[:,k]
            if k:
                power = abs(current[:,k])**2
                mass = power.sum(1)
                centers[idx,k] = np.divide((power*freq).sum(1),mass,
                    out=centers[idx,k].copy(),where=mass>1e-30)
        updates[idx] = (abs(current-old)**2).sum(axis=(1,2))/120
        modes[idx] = current
        iterations[idx] = step
        active[idx] = updates[idx] > tolerance
    bands = np.fft.irfft(modes,n=120,axis=2)[:,:,30:90].transpose(0,2,1)
    bands = np.take_along_axis(bands,centers.argsort(axis=1)[:,None,:],axis=2)
    bands *= scale[:,None,None]
    return bands, dict(iterations=iterations, update=updates, converged=~active)
