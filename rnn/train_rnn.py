"""RNN line: EEGIS imagined-speech classification (9 classes) with PyTorch.

Baseline (Deliverable 1) = LSTM(64) -> LSTM(32) -> Dense(32) -> 9, dropout 0.3, Adam 1e-3,
batch 512, early stopping on val_loss. Every flag below is one controlled change.

Deliverable 3 additions
* --feature bandpower : sequence of short-time log band-power (5 bands x 14 channels, 15 steps).
* --arch crnn         : Conv1d front-end (temporal filters + downsampling) before the recurrent layers.
* --pool attn         : additive attention pooling over time.
* window-level metrics: soft voting of the 12 chunks of each 8-s window (reported next to chunk metrics).
"""
import argparse, random
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import (add_train_args, evaluate, finish_run, fit, run_done, seed_worker, set_seed,
                    split_indices, window_metrics)
from data_eeg import CLASS_NAMES, bandpower_sequence, load_eegis

GATES = {"lstm": 4, "gru": 3, "rnn": 1}


class RNNClassifier(nn.Module):
    def __init__(self, in_dim, n_classes=9, cell="lstm", hidden=(64, 32), bidirectional=False,
                 dropout=0.3, input_norm=False, pool="last", head_hidden=32,
                 arch="rnn", conv_ch=64, conv_stride=2, conv_layers=2):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        self.input_norm = nn.LayerNorm(in_dim) if input_norm else nn.Identity()
        self.conv = None
        d = in_dim
        if arch == "crnn":                      # temporal convolution front-end (B,C,T)
            blocks = []
            for _ in range(conv_layers):
                blocks += [nn.Conv1d(d, conv_ch, kernel_size=7, stride=conv_stride, padding=3),
                           nn.BatchNorm1d(conv_ch), nn.ReLU(), nn.Dropout(dropout)]
                d = conv_ch
            self.conv = nn.Sequential(*blocks)
        self.layers = nn.ModuleList()
        for h in hidden:
            self.layers.append(rnn(d, h, batch_first=True, bidirectional=bidirectional))
            d = h * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 1)) if pool == "attn" else None
        self.head = nn.Sequential(nn.Linear(d, head_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, n_classes))
        self.pool, self.bi, self.H = pool, bidirectional, hidden[-1]

    def forward(self, x):                       # x: (B, T, C)
        x = self.input_norm(x)
        if self.conv is not None:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        for layer in self.layers:
            x, _ = layer(x); x = self.drop(x)
        if self.pool == "mean":
            z = x.mean(dim=1)
        elif self.pool == "attn":
            w = torch.softmax(self.attn(x), dim=1)          # (B, T, 1)
            z = (w * x).sum(dim=1)
        elif self.bi:                           # last step of fwd pass + first step of bwd pass
            z = torch.cat([x[:, -1, :self.H], x[:, 0, self.H:]], dim=1)
        else:
            z = x[:, -1]
        return self.head(z)


def estimate_macs(model, T):
    """Approximate multiply-accumulates for one input sequence of length T (analytic count)."""
    macs, t = 0, T
    if model.conv is not None:
        for m in model.conv:
            if isinstance(m, nn.Conv1d):
                t = (t + 2 * m.padding[0] - m.kernel_size[0]) // m.stride[0] + 1
                macs += t * m.kernel_size[0] * m.in_channels * m.out_channels
    for layer in model.layers:
        g = GATES[{nn.LSTM: "lstm", nn.GRU: "gru", nn.RNN: "rnn"}[type(layer)]]
        dirs = 2 if layer.bidirectional else 1
        macs += dirs * t * g * (layer.input_size * layer.hidden_size + layer.hidden_size ** 2)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features * (t if model.attn is not None and m in model.attn else 1)
    return int(macs)


def make_augment(noise, scale, shift):
    """Train-time augmentation on normalised (B,T,C) batches: gaussian noise, per-channel
    amplitude scaling and a circular time shift (one shift per batch)."""
    if noise <= 0 and scale <= 0 and shift <= 0:
        return None
    def aug(x):
        if noise > 0:
            x = x + noise * torch.randn_like(x)
        if scale > 0:
            x = x * (1 + scale * (2 * torch.rand(x.size(0), 1, x.size(2), device=x.device) - 1))
        if shift > 0:
            x = torch.roll(x, random.randint(-shift, shift), dims=1)
        return x
    return aug


def main():
    p = add_train_args(argparse.ArgumentParser())
    p.set_defaults(batch=512)                       # Deliverable-1 value (new runs pass --batch 64)
    p.add_argument("--data_root", default="data/EEGIS")
    p.add_argument("--band", default="gamma", help="raw|delta|theta|alpha|beta|gamma|all")
    p.add_argument("--feature", choices=["signal", "bandpower"], default="signal")
    p.add_argument("--bp_win", type=int, default=16); p.add_argument("--bp_hop", type=int, default=8)
    p.add_argument("--demean", action="store_true", help="remove per-chunk channel mean (use with raw)")
    p.add_argument("--arch", choices=["rnn", "crnn"], default="rnn")
    p.add_argument("--conv_ch", type=int, default=64); p.add_argument("--conv_stride", type=int, default=2)
    p.add_argument("--cell", choices=["lstm", "gru", "rnn"], default="lstm")
    p.add_argument("--hidden", default="64,32"); p.add_argument("--bi", action="store_true")
    p.add_argument("--pool", choices=["last", "mean", "attn"], default="last")
    p.add_argument("--input_norm", action="store_true")
    p.add_argument("--aug_noise", type=float, default=0.0); p.add_argument("--aug_scale", type=float, default=0.0)
    p.add_argument("--aug_shift", type=int, default=0)
    cfg = p.parse_args()
    if cfg.skip_existing and run_done(cfg.run_id):
        print(f"[{cfg.run_id}] ya está en el log -> se omite"); return
    set_seed(cfg.seed); device = "cuda" if torch.cuda.is_available() else "cpu"

    band = "all" if cfg.feature == "bandpower" else cfg.band
    X, y, fidx, groups = load_eegis(cfg.data_root, band)
    if cfg.demean:
        X = X - X.mean(axis=1, keepdims=True)
    if cfg.feature == "bandpower":
        X = bandpower_sequence(X, cfg.bp_win, cfg.bp_hop)
    tr, va, te = split_indices(y, groups, cfg.split, cfg.split_seed)
    mu, sd = X[tr].mean(axis=(0, 1), keepdims=True), X[tr].std(axis=(0, 1), keepdims=True)
    Xn = ((X - mu) / (sd + 1e-8)).astype(np.float32)
    print(f"feature={cfg.feature} band={band} X={X.shape} split={cfg.split} "
          f"train/val/test={len(tr)}/{len(va)}/{len(te)} device={device}")

    g = torch.Generator(); g.manual_seed(cfg.seed)
    mk = lambda ids, shuffle: DataLoader(TensorDataset(torch.from_numpy(Xn[ids]), torch.from_numpy(y[ids])),
                                         batch_size=cfg.batch, shuffle=shuffle, generator=g,
                                         worker_init_fn=seed_worker)
    train_l, val_l, test_l = mk(tr, True), mk(va, False), mk(te, False)

    hidden = tuple(int(h) for h in cfg.hidden.split(","))
    model = RNNClassifier(Xn.shape[2], 9, cfg.cell, hidden, cfg.bi, cfg.dropout, cfg.input_norm, cfg.pool,
                          arch=cfg.arch, conv_ch=cfg.conv_ch, conv_stride=cfg.conv_stride)
    macs = estimate_macs(model, Xn.shape[1])
    hist, best_ep, ep_run, secs = fit(model, train_l, val_l, cfg, device, 9,
                                      make_augment(cfg.aug_noise, cfg.aug_scale, cfg.aug_shift))
    val, test = evaluate(model, val_l, device, 9), evaluate(model, test_l, device, 9)
    wv, wt = window_metrics(val, groups[va], 9), window_metrics(test, groups[te], 9)
    other = {k: getattr(cfg, k) for k in ["band", "feature", "split", "arch", "cell", "hidden", "bi", "pool",
             "input_norm", "dropout", "wd", "sched", "clip", "label_smoothing", "aug_noise", "aug_scale",
             "aug_shift", "demean", "monitor", "patience", "split_seed"]}
    name = (f"{'CRNN-' if cfg.arch == 'crnn' else ''}{cfg.cell.upper()}{'-bi' if cfg.bi else ''}{cfg.hidden}"
            f"{'-attn' if cfg.pool == 'attn' else ''}{'/BP' if cfg.feature == 'bandpower' else ''}")
    finish_run(cfg, "RNN", name, model, hist, best_ep, ep_run, secs, val, test, other,
               dict(test_idx=te, test_file_idx=fidx[te], test_class=y[te], test_groups=groups[te],
                    val_y_true=val["y_true"], val_y_pred=val["y_pred"], val_groups=groups[va],
                    win_test_true=wt["y_true"], win_test_pred=wt["y_pred"]),
               dict(mean=torch.from_numpy(mu), std=torch.from_numpy(sd)), macs=macs, win_val=wv, win_test=wt)


if __name__ == "__main__":
    main()
