"""Tablas LaTeX y macros del informe (línea CNN) a partir de resultados_finales/tablas.
Uso: python make_cnn_tables.py --tab <carpeta tablas> --sel <seleccion_final.json> --out <report/generated>"""
import argparse, json, os
import numpy as np, pandas as pd

NOMBRES = {"B0": "B0 (base E1)", "E1": "E1 (lr 3e-4)", "E3": "E3 (doble conv. + BN)", "E4": "E4 (GroupNorm + AdamW)",
           "E5": "E5 (E4 + fotom. + coseno)", "TL_effnetb0": "EfficientNetB0 (TL)", "RF_histograma": "RF histograma"}


def f(v, d=3):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def pm(m, s):
    return f(m) if pd.isna(s) else f"{f(m)} $\\pm$ {f(s)}"


def tabla(path, header, rows, spec):
    L = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    L += [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tab", required=True); ap.add_argument("--sel", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); T = lambda n: os.path.join(a.tab, n); os.makedirs(a.out, exist_ok=True); O = lambda n: os.path.join(a.out, n)
    sel = json.load(open(a.sel, encoding="utf-8"))
    fam = pd.read_csv(T("tabla_final_familias.csv"), index_col=0)
    det = pd.read_csv(T("tabla_final_test.csv"))
    M = {}

    # 1. Tabla principal: familias (media ± sd entre semillas) con costo computacional
    orden = [k for k in ["RF_histograma", "B0", "E1", "E4", "E5", "E3", "TL_effnetb0"] if k in fam.index]
    rows = []
    for k in orden:
        r = fam.loc[k]
        rows.append([("\\textbf{" + NOMBRES.get(k, esc(k)) + "}") if k == sel["familia"] else NOMBRES.get(k, esc(k)),
                     str(int(r["n"])), pm(r["val_f1"], r["val_f1_sd"]), pm(r["test_acc"], r["test_acc_sd"]),
                     pm(r["test_f1"], r["test_f1_sd"]),
                     "--" if pd.isna(r["params"]) else f"{r['params']/1e6:.2f} M",
                     "--" if pd.isna(r["macs_M"]) else f"{r['macs_M']/1e3:.2f}",
                     f(r["tiempo_min"], 1), f(r["ms_img"], 2)])
    tabla(O("cnn_final.tex"), ["Modelo", "$n$", "F1 val", "Acc. test", "F1 test", "Parám.", "GMACs", "Entr. (min)", "ms/img"],
          rows, "lrrrrrrrr")

    # 2. Detalle por corrida con IC 95 % (bootstrap)
    rows = [[esc(r["id"]), f(r["val_macro_f1"]), f(r["test_acc"]), esc(r["test_acc_ic95"]), f(r["test_macro_f1"]), esc(r["test_f1_ic95"]),
             " / ".join(f(r[f"test_f1_{c}"], 2) for c in ["cyst", "normal", "stone", "tumor"])] for _, r in det.iterrows()]
    tabla(O("cnn_test_detalle.tex"), ["Corrida", "F1 val", "Acc. test", "IC 95\\%", "F1 test", "IC 95\\%", "F1 cyst/normal/stone/tumor"],
          rows, "lrrrrrr")

    # 3. Ablaciones (régimen corto, referencia A0_corto)
    if os.path.exists(T("tabla_ablaciones.csv")):
        ab = pd.read_csv(T("tabla_ablaciones.csv"), index_col=0)
        txt = {"A0_corto": "Referencia: E5 con 25 ép. (GN, fotom., coseno, AdamW)", "A1_batchnorm": "GroupNorm $\\to$ BatchNorm",
               "A2_sin_fotometrico": "Sin aumento de contraste/brillo", "A3_lr_constante": "Coseno $\\to$ lr constante",
               "A4_adam": "AdamW $\\to$ Adam", "A5_res320": "Resolución 320", "A6_class_weights": "Pesos de clase"}
        rows = [[esc(k), txt.get(k, ""), f(r["val_acc"]), f(r["f1_macro"]), "--" if k == "A0_corto" else f"{r['delta_f1_vs_A0']:+.3f}",
                 f(r["tiempo_min"], 1)] for k, r in ab.iterrows()]
        tabla(O("cnn_ablaciones.tex"), ["Exp.", "Cambio", "Acc. val", "F1 val", "$\\Delta$F1", "min"], rows, "llrrrr")

    # 4. Fuga por partición + RF
    fu = pd.read_csv(T("fuga_por_particion.csv")); rf = pd.read_csv(T("baselines_rf.csv"))
    rows = []
    for _, r in fu.iterrows():
        g = lambda b: rf[(rf.baseline == b) & (rf.particion == r["particion"])]["accuracy"]
        rows.append([esc(r["particion"]), str(r["grupos_que_cruzan"]), f(r["val_con_casi_duplicado_en_train_%"], 1),
                     f(g("RF histograma crudo").iloc[0]), f(g("RF histograma normalizado").iloc[0])])
    tabla(O("cnn_fuga.tex"), ["Partición", "Grupos cruzados", "\\% val con casi-dup. en train", "RF hist. crudo", "RF hist. norm."],
          rows, "lrrrr")

    # 5. Por clase en test del modelo final y pares de error
    rep = pd.read_csv(T("final_reporte_test.csv"), index_col=0)
    rows = [[esc(c), f(rep.loc[c, "precision"]), f(rep.loc[c, "recall"]), f(rep.loc[c, "f1-score"]), str(int(rep.loc[c, "support"]))]
            for c in ["cyst", "normal", "stone", "tumor", "macro avg"]]
    rows[-1][0] = r"\textit{promedio macro}"
    tabla(O("cnn_perclass_test.tex"), ["Clase", "Precisión", "Recall", "F1", "Soporte"], rows, "lrrrr")
    pe = pd.read_csv(T("final_pares_error_test.csv")).head(6)
    tabla(O("cnn_pares_error.tex"), ["Real", "Predicha", "$n$", "\\% de la clase real"],
          [[r["real"], r["pred"], str(r["n"]), f(r["pct_de_la_clase_real"], 1)] for _, r in pe.iterrows()], "llrr")

    # 6. Macros
    fin = det[det["id"] == sel["checkpoint"]].iloc[0]; F = fam.loc[sel["familia"]]
    M.update(CnnFinalFam=NOMBRES.get(sel["familia"], esc(sel["familia"])), CnnFinalId=esc(sel["checkpoint"]),
             CnnFinalAcc=f(fin["test_acc"]), CnnFinalF=f(fin["test_macro_f1"]), CnnFinalAccCI=esc(fin["test_acc_ic95"]),
             CnnFinalFCI=esc(fin["test_f1_ic95"]), CnnFamAcc=pm(F["test_acc"], F["test_acc_sd"]), CnnFamF=pm(F["test_f1"], F["test_f1_sd"]),
             CnnFamValF=pm(F["val_f1"], F["val_f1_sd"]), CnnFamN=str(int(F["n"])),
             CnnNErr=str(len(pd.read_csv(T("final_errores_test.csv")))), CnnNTest=str(int(rep.loc["macro avg", "support"])),
             CnnTopErr=f"{pe.iloc[0]['real']}$\\rightarrow${pe.iloc[0]['pred']} ({pe.iloc[0]['n']}; {pe.iloc[0]['pct_de_la_clase_real']:.1f}\\,\\%)")
    for k, nm in [("RF_histograma", "Rf"), ("E3", "Ethree"), ("TL_effnetb0", "Tl"), ("E5", "Efive"), ("B0", "Bzero")]:
        if k in fam.index:
            r = fam.loc[k]
            M[f"Cnn{nm}Acc"] = pm(r["test_acc"], r["test_acc_sd"]); M[f"Cnn{nm}F"] = pm(r["test_f1"], r["test_f1_sd"])
            M[f"Cnn{nm}ValF"] = pm(r["val_f1"], r["val_f1_sd"]); M[f"Cnn{nm}N"] = str(int(r["n"]))
            M[f"Cnn{nm}Params"] = "--" if pd.isna(r["params"]) else f"{r['params']/1e6:.2f}\\,M"
            M[f"Cnn{nm}Ms"] = f(r["ms_img"], 2); M[f"Cnn{nm}Min"] = f(r["tiempo_min"], 1)
            M[f"Cnn{nm}Gmacs"] = "--" if pd.isna(r["macs_M"]) else f"{r['macs_M']/1e3:.2f}"
    with open(O("cnn_macros.tex"), "w", encoding="utf-8") as fh:
        fh.write("".join(f"\\def\\{k}{{{v}}}\n" for k, v in M.items()))
    print("OK:", sorted(x for x in os.listdir(a.out) if x.startswith("cnn_")))
    for k, v in M.items():
        print(f"{k:16s} {v}")
