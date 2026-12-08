"""Shared utilities: seeding, splits, training loop, evaluation and experiment log."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS
import datetime, hashlib, json, random, subprocess, time
import numpy as np
import pandas as pd

LOG_PATH = "logs/experiment_log.csv"
LOG_COLUMNS = ["id", "line", "date", "commit", "seed", "model", "changes", "lr", "batch",
               "epochs", "best_epoch", "other_hp", "params", "macs", "train_acc", "val_loss", "val_acc",
               "val_f1", "test_acc", "test_f1", "val_win_acc", "val_win_f1", "test_win_acc", "test_win_f1",
               "time_s", "notes"]
CODE_FILES = ("common.py", "data_eeg.py", "train_rnn.py")


# ----------------------------------------------------------------- reproducibility
def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    s = np.random.get_state()[1][0] % 2**32
    np.random.seed(s + worker_id); random.seed(s + worker_id)


def git_commit():
    """Short git commit if the folder is a repo with commits; otherwise a hash of the code files,
    so every run stays traceable to the exact code that produced it."""
    try:
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                    stderr=subprocess.DEVNULL).decode().strip()
        if c:
            return c
    except Exception:
        pass
    h = hashlib.sha256()
    for f in CODE_FILES:
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    return "code-" + h.hexdigest()[:8]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------- splits
def split_indices(y, groups, mode="group", split_seed=42, val_frac=0.15, test_frac=0.15):
    """Return train/val/test index arrays.

    mode="random": stratified random split of samples (protocol used in Deliverable 1).
    mode="group" : stratified split of *groups* (8-s EEG windows), so overlapping samples never
                   straddle two partitions.
    """
    y = np.asarray(y); idx = np.arange(len(y))
    if mode == "random":
        from sklearn.model_selection import train_test_split
        tr, tmp = train_test_split(idx, test_size=val_frac + test_frac,
                                   random_state=split_seed, stratify=y)
        va, te = train_test_split(tmp, test_size=test_frac / (val_frac + test_frac),
                                  random_state=split_seed, stratify=y[tmp])
        return np.sort(tr), np.sort(va), np.sort(te)
    rng = np.random.RandomState(split_seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        g = rng.permutation(np.unique(groups[y == c]))
        n_te = max(1, int(round(test_frac * len(g))))
        n_va = max(1, int(round(val_frac * len(g))))
        for part, sel in ((te, g[:n_te]), (va, g[n_te:n_te + n_va]), (tr, g[n_te + n_va:])):
            part.append(idx[(y == c) & np.isin(groups, sel)])
    return tuple(np.sort(np.concatenate(p)) for p in (tr, va, te))


# ----------------------------------------------------------------- evaluation
def evaluate(model, loader, device, n_classes):
    import torch, torch.nn.functional as F
    from sklearn.metrics import accuracy_score, f1_score
    model.eval(); ys, ps, probs, tot, n = [], [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            tot += F.cross_entropy(out, y, reduction="sum").item(); n += len(y)
            probs.append(torch.softmax(out, 1).cpu().numpy())
            ps.append(out.argmax(1).cpu().numpy()); ys.append(y.cpu().numpy())
    y_true, y_pred, probs = np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)
    return dict(loss=tot / n, acc=accuracy_score(y_true, y_pred),
                f1=f1_score(y_true, y_pred, average="macro", labels=list(range(n_classes)),
                            zero_division=0),
                y_true=y_true, y_pred=y_pred, probs=probs)


def window_metrics(res, groups, n_classes):
    """Soft voting over the 12 chunks of each 8-s window: one prediction per window."""
    from sklearn.metrics import accuracy_score, f1_score
    groups = np.asarray(groups); ug = np.unique(groups)
    yt = np.array([res["y_true"][groups == g][0] for g in ug])
    yp = np.array([res["probs"][groups == g].mean(0).argmax() for g in ug])
    return dict(acc=accuracy_score(yt, yp),
                f1=f1_score(yt, yp, average="macro", labels=list(range(n_classes)), zero_division=0),
                y_true=yt, y_pred=yp, n=len(ug))


# ----------------------------------------------------------------- training loop
def fit(model, train_loader, val_loader, cfg, device, n_classes, augment=None):
    """AdamW + optional scheduler / grad clipping / label smoothing / early stopping.
    Keeps the weights of the best epoch according to cfg.monitor (val_loss or val_f1)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    model.to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    if cfg.sched == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    elif cfg.sched == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, cfg.epochs // 3), gamma=0.3)
    else:
        sched = None
    minimize = cfg.monitor == "val_loss"
    best = np.inf if minimize else -np.inf
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr"]}
    best_state, best_epoch, bad, t0 = None, 0, 0, time.time()
    for ep in range(1, cfg.epochs + 1):
        model.train(); tl = ta = n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if augment is not None:
                x = augment(x)
            opt.zero_grad(set_to_none=True)
            out = model(x); loss = crit(out, y); loss.backward()
            if cfg.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            tl += F.cross_entropy(out.detach(), y, reduction="sum").item()
            ta += (out.argmax(1) == y).sum().item(); n += len(y)
        v = evaluate(model, val_loader, device, n_classes)
        for k, val in zip(hist, [tl / n, ta / n, v["loss"], v["acc"], v["f1"], opt.param_groups[0]["lr"]]):
            hist[k].append(float(val))
        if sched is not None:
            sched.step()
        score = v["loss"] if minimize else v["f1"]
        if (score < best - 1e-6) if minimize else (score > best + 1e-6):
            best, best_epoch, bad = score, ep, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0 or bad == 0:
            print(f"ep {ep:03d} | train {tl/n:.4f}/{ta/n:.3f} | val {v['loss']:.4f}/{v['acc']:.3f} "
                  f"f1 {v['f1']:.3f} | best@{best_epoch}", flush=True)
        if bad >= cfg.patience:
            print(f"Early stopping at epoch {ep}."); break
    model.load_state_dict(best_state)
    return hist, best_epoch, ep, time.time() - t0


# ----------------------------------------------------------------- logging
def run_done(run_id, path=LOG_PATH):
    """True if run_id already has a row in the log (lets Colab resume after a disconnect)."""
    return os.path.exists(path) and run_id in set(pd.read_csv(path)["id"])


def log_run(row, path=LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=LOG_COLUMNS)
    df = df[df["id"] != row["id"]]                       # re-running an id replaces its row
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df = df[[c for c in LOG_COLUMNS if c in df.columns] + [c for c in df.columns if c not in LOG_COLUMNS]]
    df.to_csv(path, index=False)


def finish_run(cfg, line, model_name, model, hist, best_epoch, epochs_run, secs,
               val, test, other_hp, extra_arrays, state_extra=None, macs=None, win_val=None, win_test=None):
    """Persist config/history/predictions/checkpoint and append one row to the log."""
    import torch
    run_dir = os.path.join("runs", cfg.run_id); os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(cfg), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    json.dump(hist, open(os.path.join(run_dir, "history.json"), "w"))
    np.savez(os.path.join(run_dir, "preds.npz"), y_true=test["y_true"], y_pred=test["y_pred"],
             probs=test["probs"], val_probs=val["probs"], **extra_arrays)
    torch.save({"state_dict": model.state_dict(), "config": vars(cfg), **(state_extra or {})},
               os.path.join(run_dir, "best.pt"))
    wv, wt = win_val or {}, win_test or {}
    log_run(dict(id=cfg.run_id, line=line, date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                 commit=git_commit(), seed=cfg.seed, model=model_name, changes=cfg.changes,
                 lr=cfg.lr, batch=cfg.batch, epochs=epochs_run, best_epoch=best_epoch,
                 other_hp=json.dumps(other_hp, sort_keys=True), params=count_params(model), macs=macs,
                 train_acc=round(hist["train_acc"][best_epoch - 1], 4),
                 val_loss=round(val["loss"], 4), val_acc=round(val["acc"], 4), val_f1=round(val["f1"], 4),
                 test_acc=round(test["acc"], 4), test_f1=round(test["f1"], 4),
                 val_win_acc=round(wv.get("acc", np.nan), 4), val_win_f1=round(wv.get("f1", np.nan), 4),
                 test_win_acc=round(wt.get("acc", np.nan), 4), test_win_f1=round(wt.get("f1", np.nan), 4),
                 time_s=round(secs, 1), notes=cfg.notes))
    print(f"\n[{cfg.run_id}] train acc {hist['train_acc'][best_epoch - 1]:.3f} | val acc/F1 {val['acc']:.4f}/{val['f1']:.4f}"
          f" | test acc/F1 {test['acc']:.4f}/{test['f1']:.4f} | window test acc {wt.get('acc', np.nan):.3f} | {secs:.0f}s")


def add_train_args(p):
    p.add_argument("--run_id", required=True)
    p.add_argument("--skip_existing", action="store_true", help="do nothing if run_id is already in the log")
    p.add_argument("--changes", default="baseline"); p.add_argument("--notes", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["group", "random"], default="group")
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=64); p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--monitor", choices=["val_loss", "val_f1"], default="val_loss")
    p.add_argument("--sched", choices=["none", "cosine", "step"], default="none")
    p.add_argument("--clip", type=float, default=0.0); p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.3)
    return p
