"""EEGIS loading (numpy only). Each CSV = one 1-s chunk (128 samples x 14 channels).

Chunks of the same 8-s window overlap by 48 samples and each window holds 12 consecutive
files (idx // 12), so we expose a `groups` array to split by window and avoid leakage.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
CLASS_NAMES = ["Reposo", "Ayuda", "Baño", "Dolor", "Gracias", "Hambre", "No", "Sed", "Sí"]
CHUNKS_PER_WINDOW = 12


def find_root(root):
    root = Path(root)
    if (root / "raw").is_dir():
        return root
    for sub in root.iterdir():
        if sub.is_dir() and (sub / "raw").is_dir():
            return sub
    raise FileNotFoundError(f"No 'raw/' folder found under {root}")


def _read(path):
    return pd.read_csv(path, index_col=0).to_numpy(np.float32)


def _load_band(root, band):
    X, y, fidx = [], [], []
    for c in range(9):
        d = Path(root) / band / f"class_{c}"
        for f in sorted((f for f in d.iterdir() if f.suffix == ".csv"), key=lambda f: int(f.stem)):
            a = _read(f)
            if a.shape != (128, 14):
                print("skipping", f, a.shape); continue
            X.append(a); y.append(c); fidx.append(int(f.stem))
    y, fidx = np.array(y, np.int64), np.array(fidx, np.int64)
    groups = y * 100000 + fidx // CHUNKS_PER_WINDOW
    return np.stack(X), y, fidx, groups


def load_eegis(root, band="gamma", cache_dir="data/cache"):
    """Return X (N,128,C), y, file_idx, groups. band in BANDS, 'raw' or 'all' (5 bands -> 70 ch)."""
    cache = Path(cache_dir) / f"eegis_{band}.npz"
    if cache.exists():
        d = np.load(cache); return d["X"], d["y"], d["file_idx"], d["groups"]
    if band == "all":
        parts = [load_eegis(root, b, cache_dir) for b in BANDS]
        for p in parts[1:]:
            assert np.array_equal(p[1], parts[0][1]) and np.array_equal(p[2], parts[0][2])
        return np.concatenate([p[0] for p in parts], axis=2), parts[0][1], parts[0][2], parts[0][3]
    out = _load_band(find_root(root), band)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=out[0], y=out[1], file_idx=out[2], groups=out[3])
    return out


def bandpower_sequence(X, win=16, hop=8, eps=1e-6):
    """Short-time log-power of band-filtered signals.

    X: (N, 128, C) band-passed EEG (C = 70 for the 5 bands x 14 channels).
    Returns (N, T, C) with T = (128 - win) // hop + 1 (15 for win=16, hop=8): the log of the mean
    squared amplitude in each sliding window, i.e. a sequence of band-power features per channel.
    """
    X = np.asarray(X, np.float32)
    X = X - X.mean(axis=1, keepdims=True)                 # remove per-chunk DC offset
    starts = range(0, X.shape[1] - win + 1, hop)
    P = np.stack([(X[:, s:s + win] ** 2).mean(axis=1) for s in starts], axis=1)
    return np.log(P + eps).astype(np.float32)


def check_window_structure(root, n=36):
    """Sanity check on RAW chunks: chunk i+1 must start with the last 48 samples of chunk i,
    except at window borders (every 12 files)."""
    root = find_root(root)
    for c in range(9):
        flags = []
        for i in range(n):
            a = _read(root / "raw" / f"class_{c}" / f"{i}.csv")
            b = _read(root / "raw" / f"class_{c}" / f"{i+1}.csv")
            flags.append("1" if np.allclose(a[80:], b[:48]) else "0")
        print(f"class_{c} overlap(i,i+1): {''.join(flags)}")
    print("Expected: a '0' exactly after every 12th chunk -> windows of 12 chunks.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/EEGIS"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--build_cache", action="store_true")
    a = ap.parse_args()
    if a.check:
        check_window_structure(a.data_root)
    if a.build_cache:
        for b in ["raw"] + BANDS:
            X, y, *_ = load_eegis(a.data_root, b); print(b, X.shape, np.bincount(y))
