"""Tablas y figuras del reporte (línea RNN) a partir de logs/experiment_log.csv y runs/<id>/.
Uso: python analyze.py        Salidas: figures/*.pdf|png, report/generated/*.tex y logs/resumen_rnn.csv"""
import argparse, json, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from data_eeg import CHANNELS, CLASS_NAMES, load_eegis

GEN, FIG = "report/generated", "figures"
CHANCE = 1 / 9


def save(name):
    plt.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); plt.savefig(f"{FIG}/{name}.png", dpi=150, bbox_inches="tight")


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s


def write_table(name, header, rows, colspec):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, name), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def f3(v):
    return "--" if pd.isna(v) else f"{v:.3f}"


def is_ref(i): return bool(re.search(r"_R\d", i))
def is_seed(i): return bool(re.search(r"_s\d+$", i))


def ablation(d, ref_id, name, title_ref):
    if ref_id not in set(d["id"]):
        print("falta", ref_id, "-> sin tabla", name); return
    b = d[d["id"] == ref_id].iloc[0]; rows = []
    for _, r in d.sort_values("id").iterrows():
        delta = "--" if r["id"] == ref_id else ("ref." if is_ref(r["id"]) else f"{r['val_f1'] - b['val_f1']:+.3f}")
        rows.append([esc(r["id"].replace("rnn_", "")), esc(r["changes"]), f3(r.get("train_acc")), f3(r["val_f1"]), delta,
                     f3(r["test_f1"]), f"{r['params']/1e3:.1f}k", f"{r['time_s']:.0f}"])
    write_table(name, ["Exp.", "Cambio", "Acc. train", "F1 val", r"$\Delta$ F1 vs " + title_ref, "F1 test", "Parám.", "s"],
                rows, "p{1.9cm}p{4.6cm}rrrrrr")


def seeds_table(d):
    d = d.copy(); d["key"] = d["id"].str.replace(r"_s\d+$", "", regex=True)
    out = []
    for k, x in d.groupby("key"):
        if len(x) > 1:
            out.append(dict(key=k, n=len(x), val_f1=x["val_f1"].mean(), val_f1_sd=x["val_f1"].std(),
                            test_acc=x["test_acc"].mean(), test_acc_sd=x["test_acc"].std(),
                            test_f1=x["test_f1"].mean(), test_f1_sd=x["test_f1"].std(),
                            test_win_acc=x["test_win_acc"].mean(), test_win_acc_sd=x["test_win_acc"].std()))
    if out:
        rows = [[esc(o["key"].replace("rnn_", "")), str(o["n"]), f"{o['val_f1']:.3f} $\\pm$ {o['val_f1_sd']:.3f}",
                 f"{o['test_acc']:.3f} $\\pm$ {o['test_acc_sd']:.3f}", f"{o['test_f1']:.3f} $\\pm$ {o['test_f1_sd']:.3f}",
                 f"{o['test_win_acc']:.3f} $\\pm$ {o['test_win_acc_sd']:.3f}"] for o in out]
        write_table("seeds_rnn.tex", ["Configuración", "Semillas", "F1 val", "Acc. test", "F1 test", "Acc. test (ventana)"],
                    rows, "lrrrrr")
    return pd.DataFrame(out)


def full_log(df):
    rows = [[esc(r["id"].replace("rnn_", "")), esc(r["date"]), esc(r["commit"]), str(r["seed"]), f"{r['lr']:g}",
             str(r["batch"]), str(r["epochs"]), f3(r.get("train_acc")), f3(r["val_f1"]), f3(r["test_f1"]), f"{r['time_s']:.0f}"]
            for _, r in df.sort_values("id").iterrows()]
    write_table("log_all.tex", ["ID", "Fecha", "Commit", "Sem.", "LR", "Lote", "Ép.", "Acc tr", "F1 val", "F1 test", "s"],
                rows, "llllrrrrrrr")


def curves(run):
    h = json.load(open(f"runs/{run['id']}/history.json")); ep = np.arange(1, len(h["val_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, h["train_loss"], label="entrenamiento"); ax[0].plot(ep, h["val_loss"], label="validación")
    ax[0].axhline(np.log(9), color="red", ls="--", lw=.8, label="ln 9 (azar)")
    ax[0].set(xlabel="época", ylabel="entropía cruzada", title="Pérdida")
    ax[1].plot(ep, h["train_acc"], label="acc. entrenamiento"); ax[1].plot(ep, h["val_acc"], label="acc. validación")
    ax[1].plot(ep, h["val_f1"], "--", label="F1 macro validación"); ax[1].axhline(CHANCE, color="red", ls="--", lw=.8)
    ax[1].set(xlabel="época", title="Métricas")
    for a in ax:
        a.axvline(run["best_epoch"], color="gray", ls=":", lw=1); a.grid(alpha=.3); a.legend(fontsize=7)
    plt.tight_layout(); save("curves_rnn_best"); plt.close()


def plot_cm(y_true, y_pred, names, fname, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.4, 4.6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xlabel="Predicha", ylabel="Real", title=title)
    ax.set_xticklabels(names, rotation=45, ha="right"); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .5 else "black")
    plt.colorbar(im, fraction=.046, label="normalizada por fila"); plt.tight_layout(); save(fname); plt.close()
    return cm


def confusion(p, names):
    cm = plot_cm(p["y_true"], p["y_pred"], names, "confusion_rnn_best", "Test (chunks de 1 s)")
    if "win_test_true" in p:
        plot_cm(p["win_test_true"], p["win_test_pred"], names, "confusion_rnn_window", "Test (ventanas de 8 s, voto suave)")
    rep = classification_report(p["y_true"], p["y_pred"], labels=range(len(names)), target_names=names,
                                output_dict=True, zero_division=0)
    rows = [[esc(n), f"{rep[n]['precision']:.3f}", f"{rep[n]['recall']:.3f}", f"{rep[n]['f1-score']:.3f}",
             str(int(rep[n]['support']))] for n in names]
    m = rep["macro avg"]
    rows.append([r"\textit{promedio macro}", f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1-score']:.3f}",
                 str(int(m['support']))])
    write_table("perclass_rnn.tex", ["Clase", "Precisión", "Recall", "F1", "Soporte"], rows, "lrrrr")
    pd.DataFrame(rep).T.to_csv("logs/reporte_test_rnn_best.csv")
    off = cm.copy(); np.fill_diagonal(off, 0); i, j = np.unravel_index(off.argmax(), off.shape)
    share = np.bincount(p["y_pred"], minlength=len(names)) / len(p["y_pred"])
    return f"{esc(names[i])}$\\rightarrow${esc(names[j])} ({off[i, j]} chunks)", names[int(share.argmax())], share.max()


def errors(run, p, names, k=8):
    X, y, fidx, _ = load_eegis("data/EEGIS", "raw")
    pos = {(int(c), int(f)): i for i, (c, f) in enumerate(zip(y, fidx))}
    wrong = np.where(p["y_true"] != p["y_pred"])[0]
    sel = wrong[np.argsort(-p["probs"][wrong, p["y_pred"][wrong]])][:k]
    nr = int(np.ceil(max(len(sel), 1) / 2)); fig = plt.figure(figsize=(10, 2.2 * nr)); rows = []
    for n, i in enumerate(sel, 1):
        c, f = int(p["test_class"][i]), int(p["test_file_idx"][i])
        x = X[pos[(c, f)]][:, [0, 2, 6]]; x = x - x.mean(0); conf = p["probs"][i, p["y_pred"][i]]
        ax = fig.add_subplot(nr, 2, n); ax.plot(x, lw=.8); ax.tick_params(labelsize=6)
        ax.set_title(f"#{n} real={names[p['y_true'][i]]} pred={names[p['y_pred'][i]]} (p={conf:.2f})", fontsize=8)
        if n == 1: ax.legend([CHANNELS[j] for j in (0, 2, 6)], fontsize=6, ncol=3)
        rows.append([str(n), esc(f"class_{c}/{f}.csv"), names[p["y_true"][i]], names[p["y_pred"][i]], f"{conf:.2f}"])
    plt.tight_layout(); save("errors_rnn"); plt.close()
    write_table("errors_rnn.tex", ["\\#", "Archivo", "Real", "Predicha", "Conf."], rows, "rllll")
    return len(wrong), len(p["y_true"])


def bar_compare(d, rf=None):
    d = d[~d["id"].map(is_seed)].sort_values("val_f1")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(d))))
    col = ["#c44e52" if is_ref(i) else ("#4c72b0" if "_F" in i else "#9da9bb") for i in d["id"]]
    ax.barh([i.replace("rnn_", "") for i in d["id"]], d["val_f1"], color=col)
    ax.axvline(CHANCE, color="k", ls="--", lw=1, label="azar (1/9)")
    if rf is not None:
        ax.axvline(rf, color="green", ls=":", lw=1.2, label=f"RF potencia de banda ({rf:.3f})")
    ax.set_xlabel("F1 macro de validación (chunks)"); ax.legend(fontsize=7); ax.grid(axis="x", alpha=.3)
    ax.set_title("RNN: entrega 2 (gris), entrega 3 (azul), referencias con fuga (rojo)")
    plt.tight_layout(); save("comparacion_rnn_f1"); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--log", default="logs/experiment_log.csv")
    ap.add_argument("--rf_f1", type=float, default=None); a = ap.parse_args()
    os.makedirs(GEN, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(a.log); full_log(df); d = df[df["line"] == "RNN"].copy()
    ablation(d[~d["id"].map(is_seed)], "rnn_A0_baseline", "ablation_rnn.tex", "A0")
    new = d[d["id"].str.startswith("rnn_F") & ~d["id"].map(is_seed)]
    ablation(new, "rnn_F0_fix_lstm", "ablation_rnn_e3.tex", "F0")
    st = seeds_table(d); bar_compare(d, a.rf_f1)
    cand = d[~d["id"].map(is_ref) & ~d["id"].map(is_seed)]
    best = cand.sort_values(["val_f1", "val_loss"], ascending=[False, True]).iloc[0]  # selección solo por validación
    curves(best); p = dict(np.load(f"runs/{best['id']}/preds.npz"))
    top, dom, dom_share = confusion(p, CLASS_NAMES); nerr, ntot = errors(best, p, CLASS_NAMES)
    m = {"Best": best["id"], "BestModel": best["model"], "BestValFmacro": best["val_f1"], "BestTestFmacro": best["test_f1"],
         "BestTestAcc": best["test_acc"], "BestTrainAcc": best.get("train_acc", np.nan),
         "BestTestWinAcc": best.get("test_win_acc", np.nan), "BestTestWinF": best.get("test_win_f1", np.nan),
         "BestParams": int(best["params"]), "BestTop": top, "DomClass": dom, "DomShare": dom_share,
         "NErr": nerr, "NTest": ntot, "NRuns": len(d)}
    for key, rid in (("Base", "rnn_A0_baseline"), ("Ref", "rnn_R0_leaky"), ("Fix", "rnn_F0_fix_lstm"), ("Leaky", "rnn_R1_leaky_best")):
        r = d[d["id"] == rid]
        if len(r):
            m.update({f"{key}TestFmacro": r.iloc[0]["test_f1"], f"{key}TestAcc": r.iloc[0]["test_acc"],
                      f"{key}ValFmacro": r.iloc[0]["val_f1"], f"{key}TrainAcc": r.iloc[0].get("train_acc", np.nan)})
    def fmt(k, v):
        if isinstance(v, (float, np.floating)): return f"{v:.3f}"
        if isinstance(v, str): return v if k.endswith("Top") else esc(v)
        return str(v)
    with open(f"{GEN}/macros.tex", "w", encoding="utf-8") as f:
        f.write("".join(f"\\def\\Rnn{k}{{{fmt(k, v)}}}\n" for k, v in m.items()))
        f.write(f"\\def\\NRunsTotal{{{len(df)}}}\n")
    pd.Series({k: v for k, v in m.items()}).to_csv("logs/resumen_rnn.csv")
    if len(st): st.to_csv("logs/semillas_rnn.csv", index=False)
    print("Mejor (por F1 de validación):", best["id"]); print(pd.Series(m))
    print("Generado:", sorted(os.listdir(GEN)))
