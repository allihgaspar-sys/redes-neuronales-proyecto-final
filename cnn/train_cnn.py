"""Línea CNN: clasificación de cortes de TC renal (cyst, normal, stone, tumor).

Mismo código que los cuadernos de Colab (cnn/notebooks), en forma de script.
Ejemplos:
  python train_cnn.py --base_dir /ruta/PF_NN_CNN_R --exp E3 --seed 42
  python train_cnn.py --base_dir /ruta/PF_NN_CNN_R --exp TL_effnetb0
  python train_cnn.py --base_dir /ruta/PF_NN_CNN_R --final      # selección por validación + test una vez
<base_dir>/dataset debe contener cyst/ normal/ stone/ tumor/. Los resultados van a <base_dir>/resultados_finales.
"""
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--base_dir", required=True, help="carpeta con dataset/ y donde se crea resultados_finales/")
_ap.add_argument("--data_dir", default=None, help="copia local del dataset (opcional, más rápida)")
_ap.add_argument("--exp", default="E3", help="B0, E1, E2, E3, E4, E5, A0_corto, A1_batchnorm, ..., TL_effnetb0")
_ap.add_argument("--seed", type=int, default=42)
_ap.add_argument("--epochs", type=int, default=50)
_ap.add_argument("--final", action="store_true", help="consolidar, elegir por validación y evaluar en test")
ARGS = _ap.parse_args()


# ---- configuración ----

# 1. Drive, imports y CONFIGURACIÓN ÚNICA

import os, re, json, shutil, time, hashlib, platform, datetime, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score
try:
    from IPython.display import display
except ImportError:
    display = print
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- Rutas ----------------
BASE_DIR     = Path(ARGS.base_dir)
DATASET_PATH = BASE_DIR / "dataset"                 # carpeta con cyst/ normal/ stone/ tumor/
OUT          = BASE_DIR / "resultados_finales"      # TODO se guarda aquí
RUNS, FIG, TAB, CACHE = OUT/"corridas", OUT/"figuras_informe", OUT/"tablas", OUT/"cache"
for d in (RUNS, FIG, TAB, CACHE):
    d.mkdir(parents=True, exist_ok=True)
LOCAL_PATH   = Path(ARGS.data_dir) if ARGS.data_dir else DATASET_PATH       # copia en disco local (mucho más rápida que Drive)

# Archivos de ejecuciones anteriores que se reutilizan SI existen (ahorran tiempo y fijan el mismo split del reporte)
OLD_E5_DIR   = BASE_DIR / "resultados_e5"

# ---------------- Configuración ----------------
VERSION_CODIGO = "cnn_entrega3_v1"
TAREA = ARGS.exp if not ARGS.final else "final"
SPLIT_SEED   = 42          # semilla de las particiones
SEMILLA_BASE = 42          # semilla de entrenamiento de las corridas principales
UMBRAL       = 0.04        # distancia coseno para agrupar casi-duplicados
EPOCAS       = ARGS.epochs
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
REUSAR_PARTICION_ANTERIOR = True   # True: si existe resultados_e5/particiones_e5.csv se reutiliza el split agrupado (mismo conjunto de validación del reporte)

INCLUIR_PARTICION_IMAGEN = True    # entrena B0 y E4 también con partición por imagen (cuantifica la fuga)
RUN_ABLACIONES    = True           # ablaciones A1–A6 sobre una referencia de presupuesto reducido (A0_corto)
EPOCAS_ABLACION   = 25             # épocas máx. de A0_corto y A1–A6 (el coseno se comprime a este presupuesto)
PACIENCIA_ABLACION = 8             # early stopping de las ablaciones
# Ablaciones que se ENTRENAN (A0_corto siempre se incluye). Quita o añade nombres según tu tiempo.
# Opciones: A1_batchnorm, A2_sin_fotometrico, A3_lr_constante, A4_adam, A5_res320 (la más lenta), A6_class_weights
ABLACIONES_ELEGIDAS = ["A1_batchnorm", "A2_sin_fotometrico", "A3_lr_constante"]
SEMILLAS_ABLACION = [42]           # p. ej. [42, 1, 2] para 3 semillas (E5 y cada ablación; triplica el tiempo)
FORZAR            = False          # True: reentrena aunque la corrida ya esté completa
EVALUAR_TEST      = False          # True SOLO al final, una vez (celda 13)
MODELO_FINAL      = "E3"           # modelo a analizar en detalle y, si EVALUAR_TEST, a evaluar en test

keras.utils.set_random_seed(SEMILLA_BASE)
gpus = tf.config.list_physical_devices("GPU")
GPU = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU") if gpus else "CPU"
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| GPU:", GPU)
print("Resultados en:", OUT)
if not gpus:
    print("AVISO: sin GPU el entrenamiento será muy lento. Entorno de ejecución → Cambiar tipo → GPU.")

# ---- celda 3 del cuaderno ----

# 3. Limpieza: imágenes únicas por hash de píxeles (duplicados exactos)
EXT = {".jpg", ".jpeg", ".png"}
TABLA_CSV   = CACHE / "imagenes_unicas.csv"
LIMPIEZA_CSV = TAB / "resumen_limpieza.csv"

def escanear():
    raiz = LOCAL_PATH
    subs = [d for d in raiz.iterdir() if d.is_dir()]
    while len(subs) == 1:                       # carpeta contenedora extra
        raiz = subs[0]; subs = [d for d in raiz.iterdir() if d.is_dir()]
    print("Raíz de clases:", raiz)
    reg = []
    for et, clase in enumerate(sorted(d.name for d in subs)):
        for ruta in sorted((raiz / clase).rglob("*")):
            if ruta.suffix.lower() not in EXT:
                continue
            with Image.open(ruta) as im:
                im = im.convert("RGB")
                h = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                reg.append({"ruta_relativa": ruta.relative_to(LOCAL_PATH).as_posix(), "clase": clase,
                            "etiqueta": et, "ancho": im.size[0], "alto": im.size[1], "hash_pixeles": h})
    todas = pd.DataFrame(reg)
    assert (todas.groupby("hash_pixeles")["clase"].nunique() <= 1).all(), "Imágenes idénticas con etiquetas distintas"
    unicas = todas.drop_duplicates("hash_pixeles", keep="first").reset_index(drop=True)
    resumen = pd.DataFrame({"recibidas": todas.groupby("clase").size(),
                            "unicas": unicas.groupby("clase").size()})
    resumen["duplicadas_excluidas"] = resumen["recibidas"] - resumen["unicas"]
    resumen.loc["TOTAL"] = resumen.sum()
    resumen.to_csv(LIMPIEZA_CSV)
    todas[todas.duplicated("hash_pixeles", keep="first")].to_csv(TAB / "imagenes_duplicadas.csv", index=False)
    return unicas

df = None
if TABLA_CSV.exists():
    tmp = pd.read_csv(TABLA_CSV)
    if all((LOCAL_PATH / r).exists() for r in tmp["ruta_relativa"].head(100)):
        df = tmp
if df is None:
    print("Escaneando imágenes (unos minutos)...")
    df = escanear()
    df.to_csv(TABLA_CSV, index=False)
df = df.reset_index(drop=True)
df["ruta_local"] = [str(LOCAL_PATH / r) for r in df["ruta_relativa"]]
df["i"] = np.arange(len(df))

CLASS_NAMES = sorted(df["clase"].unique())
ETIQ = list(range(len(CLASS_NAMES)))
assert CLASS_NAMES == ["cyst", "normal", "stone", "tumor"], f"Clases inesperadas: {CLASS_NAMES}"
assert df.groupby("clase")["etiqueta"].first().reindex(CLASS_NAMES).tolist() == ETIQ
print("Clases:", CLASS_NAMES, "| imágenes únicas:", len(df))
if LIMPIEZA_CSV.exists():
    display(pd.read_csv(LIMPIEZA_CSV, index_col=0))

# ---- celda 4 del cuaderno ----

# 4. Rasgos simples (vista, fondo, histogramas) y embeddings ResNet50 (con caché)
def cargar_cache(nombre):
    for p in (CACHE / nombre, OLD_E5_DIR / nombre):
        if p.exists():
            z = np.load(p, allow_pickle=True)
            if np.array_equal(z["ruta_relativa"], df["ruta_relativa"].to_numpy()):
                print("Caché cargada:", p)
                return {k: z[k] for k in z.files}
    return None

def rasgos(ruta):
    a = np.asarray(Image.open(ruta).convert("L").resize((128, 128)), dtype=np.float32)
    fondo = float((a < 15).mean())
    ys, xs = np.where(a >= 15)
    aspecto = 1.0 if ys.size == 0 else (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    h_raw = np.histogram(a, bins=32, range=(0, 255))[0] / a.size
    zz = (a - a.mean()) / (a.std() + 1e-6)
    h_norm = np.histogram(zz, bins=32, range=(-3, 3))[0] / a.size
    return fondo, aspecto, np.concatenate([h_raw, [a.mean() / 255, a.std() / 255]]), h_norm

R = cargar_cache("rasgos_imagenes.npz")
if R is None:
    print("Calculando rasgos (1–3 min)...")
    res = [rasgos(r) for r in df["ruta_local"]]
    R = dict(fondo=np.array([r[0] for r in res]), aspecto=np.array([r[1] for r in res]),
             X_raw=np.stack([r[2] for r in res]), X_norm=np.stack([r[3] for r in res]))
    np.savez_compressed(CACHE / "rasgos_imagenes.npz", ruta_relativa=df["ruta_relativa"].to_numpy(), **R)
fondo, aspecto, X_raw, X_norm = R["fondo"], R["aspecto"], R["X_raw"], R["X_norm"]
df["fondo"], df["aspecto"] = fondo, aspecto
df["vista"] = np.where(aspecto > 1.0, "axial", "coronal")        # heurística aproximada
display(pd.crosstab(df["clase"], df["vista"], normalize="index").round(2))
tab_fondo = df.groupby(["vista", "clase"])["fondo"].mean().unstack().round(3)
tab_fondo.to_csv(TAB / "fondo_por_vista_clase.csv"); display(tab_fondo)

Z = cargar_cache("embeddings_resnet50.npz")
if Z is None:
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input
    def _cargar(ruta):
        img = tf.io.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        return preprocess_input(tf.cast(tf.image.resize(img, (224, 224)), tf.float32))
    ds_emb = (tf.data.Dataset.from_tensor_slices(df["ruta_local"].to_numpy(dtype=str))
              .map(_cargar, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(tf.data.AUTOTUNE))
    print("Calculando embeddings ResNet50 (lento, solo una vez)...")
    E = ResNet50(include_top=False, weights="imagenet", pooling="avg", input_shape=(224, 224, 3)).predict(ds_emb, verbose=1)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    np.savez_compressed(CACHE / "embeddings_resnet50.npz", ruta_relativa=df["ruta_relativa"].to_numpy(), E=E)
    Z = {"E": E}
E = Z["E"]
print("Embeddings:", E.shape)

# ---- celda 5 del cuaderno ----

# 5. Grupos de casi-duplicados, particiones (agrupada e "por imagen") y medición de la fuga
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

N, K = len(E), 10
dist, vec = NearestNeighbors(n_neighbors=K + 1, metric="cosine", algorithm="brute").fit(E).kneighbors(E)
dist, vec = dist[:, 1:], vec[:, 1:]
d1, v1 = dist[:, 0], vec[:, 0]
filas, cols, dists = np.repeat(np.arange(N), K), vec.ravel(), dist.ravel()

def agrupar(u):
    m = dists <= u
    return connected_components(coo_matrix((np.ones(m.sum()), (filas[m], cols[m])), shape=(N, N)), directed=False)

rows = []
for u in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]:
    ng, g = agrupar(u); t = np.bincount(g)
    rows.append({"umbral": u, "grupos": ng, "mayor_grupo": int(t.max()), "imagenes_en_grupos_multiples": int(t[t > 1].sum())})
tabla_umbrales = pd.DataFrame(rows); tabla_umbrales.to_csv(TAB / "tabla_umbrales.csv", index=False)
display(tabla_umbrales)
pct = np.percentile(d1, [5, 10, 25, 50, 75]).round(3)
print("Percentiles 5/10/25/50/75 de la distancia al vecino más cercano:", pct)

n_grupos, grupo = agrupar(UMBRAL)
df["grupo"] = grupo
t = np.bincount(grupo)
print(f"Umbral {UMBRAL}: {n_grupos} grupos | {(t>1).sum()} con >1 imagen ({t[t>1].sum()} imágenes) | mayor grupo {t.max()}")
df[["ruta_relativa", "grupo"]].assign(umbral=UMBRAL).to_csv(TAB / "grupos.csv", index=False)

def guardar_pares(u, n=6):
    cand = np.where(np.abs(d1 - u) < 0.01)[0]
    if len(cand) == 0:
        print("Sin pares cerca de", u); return
    el = np.random.default_rng(0).choice(cand, min(n, len(cand)), replace=False)
    fig, axes = plt.subplots(2, len(el), figsize=(3 * len(el), 6), squeeze=False)
    for c, i in enumerate(el):
        for f, k in enumerate((i, v1[i])):
            axes[f, c].imshow(Image.open(df["ruta_local"][k]).convert("L"), cmap="gray")
            axes[f, c].set_title(f"{df['clase'][k]} | d={d1[i]:.3f}", fontsize=9); axes[f, c].axis("off")
    plt.suptitle(f"Pares con distancia coseno ≈ {u}"); plt.tight_layout()
    plt.savefig(FIG / f"grupos_pares_{int(round(u*100)):03d}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
for u in (0.02, 0.04):
    guardar_pares(u)

# ---------- Particiones ----------
df["estrato"] = df["etiqueta"].astype(str) + "_" + df["vista"]
PART_CSV = OUT / "particiones.csv"

def dividir(d, semilla):
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    resto, fold = next(sg.split(d, d["estrato"], d["grupo"]))
    return d.iloc[resto], d.iloc[fold]

if PART_CSV.exists():
    p = pd.read_csv(PART_CSV).set_index("ruta_relativa")
    df["part_agrupada"] = df["ruta_relativa"].map(p["part_agrupada"])
    df["part_imagen"] = df["ruta_relativa"].map(p["part_imagen"])
    assert df[["part_agrupada", "part_imagen"]].notna().all().all(), "particiones.csv no coincide con el dataset"
    print("Particiones cargadas de", PART_CSV)
else:
    # (a) agrupada
    if REUSAR_PARTICION_ANTERIOR and (OLD_E5_DIR / "particiones_e5.csv").exists():
        old = pd.read_csv(OLD_E5_DIR / "particiones_e5.csv").set_index("ruta_relativa")["particion"]
        df["part_agrupada"] = df["ruta_relativa"].map(old)
        assert df["part_agrupada"].notna().all(), "particiones_e5.csv no coincide con el dataset (pon REUSAR_PARTICION_ANTERIOR=False)"
        print("Split agrupado REUTILIZADO de resultados_e5/particiones_e5.csv")
    else:
        tv, test = dividir(df, SPLIT_SEED)
        train, val = dividir(tv, SPLIT_SEED)
        df["part_agrupada"] = ""
        df.loc[train.index, "part_agrupada"] = "train"
        df.loc[val.index, "part_agrupada"] = "validation"
        df.loc[test.index, "part_agrupada"] = "test"
        print("Split agrupado NUEVO")
    # (b) por imagen (protocolo de la 1.ª entrega: aleatorio estratificado, sin grupos)
    tvi, tei = train_test_split(df.index, test_size=0.20, random_state=SPLIT_SEED, stratify=df["etiqueta"])
    tri, vai = train_test_split(tvi, test_size=0.20, random_state=SPLIT_SEED, stratify=df.loc[tvi, "etiqueta"])
    df["part_imagen"] = ""
    df.loc[tri, "part_imagen"] = "train"; df.loc[vai, "part_imagen"] = "validation"; df.loc[tei, "part_imagen"] = "test"
    df[["ruta_relativa", "clase", "etiqueta", "vista", "grupo", "part_agrupada", "part_imagen"]].to_csv(PART_CSV, index=False)
    print("Particiones guardadas en", PART_CSV)

TABLAS = {}
for nombre, col in [("agrupada", "part_agrupada"), ("imagen", "part_imagen")]:
    TABLAS[nombre] = tuple(df[df[col] == s].reset_index(drop=True) for s in ("train", "validation", "test"))
    print(f"{nombre}: train {len(TABLAS[nombre][0])} | val {len(TABLAS[nombre][1])} | test {len(TABLAS[nombre][2])}")

# La partición agrupada no debe compartir grupos; verificación y medición de fuga en ambas
fuga = []
for nombre, col in [("agrupada", "part_agrupada"), ("imagen", "part_imagen")]:
    part = df[col].to_numpy()
    cruzan = int((df.groupby("grupo")[col].nunique() > 1).sum())
    esval = part == "validation"
    nn_en_train = part[v1] == "train"
    cercano = d1 <= UMBRAL
    fuga.append({"particion": nombre, "grupos_que_cruzan": cruzan,
                 "val_con_vecino_en_train_%": round(100 * (esval & nn_en_train).sum() / esval.sum(), 1),
                 "val_con_casi_duplicado_en_train_%": round(100 * (esval & nn_en_train & cercano).sum() / esval.sum(), 1)})
fuga = pd.DataFrame(fuga); fuga.to_csv(TAB / "fuga_por_particion.csv", index=False)
assert fuga.loc[fuga.particion == "agrupada", "grupos_que_cruzan"].iloc[0] == 0, "La partición agrupada cruza grupos"
display(fuga)
for nombre, col in [("agrupada", "part_agrupada"), ("imagen", "part_imagen")]:
    print("Partición:", nombre)
    display(pd.crosstab(df["clase"], df[col], margins=True))

# ---- celda 6 del cuaderno ----

# 6. Datasets tf.data
AUTOTUNE = tf.data.AUTOTUNE

def crear_ds(tabla, img=IMG_SIZE[0], batch=BATCH_SIZE, entrenamiento=False, semilla=SEMILLA_BASE):
    def cargar(ruta, etiqueta):
        im = tf.io.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
        im.set_shape([None, None, 3])
        im = tf.cast(tf.image.resize(im, (img, img), method="bilinear"), tf.float32)
        return im, tf.one_hot(etiqueta, depth=len(CLASS_NAMES))
    ds = tf.data.Dataset.from_tensor_slices((tabla["ruta_local"].to_numpy(dtype=str),
                                             tabla["etiqueta"].to_numpy(dtype=np.int32)))
    if entrenamiento:
        ds = ds.shuffle(len(tabla), seed=semilla, reshuffle_each_iteration=True)
    return ds.map(cargar, num_parallel_calls=AUTOTUNE, deterministic=True).batch(batch).prefetch(AUTOTUNE)

def cargar_imagen_np(ruta, img=IMG_SIZE[0]):
    im = tf.io.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
    im.set_shape([None, None, 3])
    return tf.cast(tf.image.resize(im, (img, img), method="bilinear"), tf.float32)

tr, va, te = TABLAS["agrupada"]
for x, y in crear_ds(tr, entrenamiento=True).take(1):
    print("Lote:", x.shape, y.shape, "| rango:", float(tf.reduce_min(x)), float(tf.reduce_max(x)))

# ---- celda 8 del cuaderno ----

# 8. Constructor de modelos, registro de experimentos y función de entrenamiento (reanudable)
from sklearn.utils.class_weight import compute_class_weight

BASE_CFG = dict(particion="agrupada", img=224, batch=32, bloques="simple", norm="bn", bn_momentum=0.99,
                filtros=[32, 64, 128, 256], drop_esp=0.0, drop_densa=0.5, aug_contraste=0.0, aug_brillo=0.0,
                opt="adam", lr=1e-3, wd=0.0, sched="plateau", es_pat=7, rl_pat=3, class_weight=False,
                epocas=EPOCAS, semilla=SEMILLA_BASE, notas="")
def cfg(**kw):
    d = dict(BASE_CFG); d.update(kw); return d

EXP = {}
EXP["B0"] = cfg(notas="Base de la entrega 1: 4×(Conv-BN-ReLU-Pool), Dropout 0.5, Adam 1e-3, ES 7, RLROP 3")
EXP["E1"] = cfg(lr=3e-4, notas="B0 con lr 3e-4")
EXP["E2"] = cfg(notas="Réplica exacta de B0: mide el ruido de ejecución en GPU")
EXP["E3"] = cfg(bloques="doble", bn_momentum=0.9, drop_densa=0.3, lr=3e-4, es_pat=12, rl_pat=5,
                notas="Doble convolución por bloque sin bias, BN momentum 0.9, Dropout 0.3")
EXP["E4"] = cfg(bloques="doble", norm="gn", drop_esp=0.1, aug_contraste=0.1, drop_densa=0.4, opt="adamw",
                lr=5e-4, wd=1e-4, es_pat=12, rl_pat=5,
                notas="GroupNorm(8), SpatialDropout 0.1, contraste 0.1, AdamW 5e-4 (wd 1e-4), RLROP")
EXP["E5"] = cfg(bloques="doble", norm="gn", drop_esp=0.1, aug_contraste=0.4, aug_brillo=0.3, drop_densa=0.4,
                opt="adamw", lr=5e-4, wd=1e-4, sched="cosine", es_pat=15,
                notas="E4 + contraste 0.4 / brillo 0.3 + lr coseno (sin RLROP), ES 15")
EXP["B0_img"] = dict(EXP["B0"], particion="imagen", notas="B0 con partición por imagen (con fuga)")
EXP["E4_img"] = dict(EXP["E4"], particion="imagen", notas="E4 con partición por imagen (con fuga)")

ABL = {   # cada una cambia UN factor respecto a A0_corto
    "A1_batchnorm":       dict(norm="bn", bn_momentum=0.9, notas="Ablación: BatchNorm en lugar de GroupNorm"),
    "A2_sin_fotometrico": dict(aug_contraste=0.0, aug_brillo=0.0, notas="Ablación: sin aumento fotométrico"),
    "A3_lr_constante":    dict(sched="const", notas="Ablación: lr constante en lugar de coseno"),
    "A4_adam":            dict(opt="adam", wd=0.0, notas="Ablación: Adam en lugar de AdamW"),
    "A6_class_weights":   dict(class_weight=True, notas="Ablación: pesos de clase balanceados"),
}
ABL["A5_res320"] = dict(img=320, notas="Ablación: resolución 320×320 (si hay OOM, bajar batch a 16 y anotarlo)")
# Referencia de las ablaciones: E5 con presupuesto reducido. Las ablaciones se comparan contra A0_corto (NO contra E5 de 50 épocas),
# para que la única diferencia sea el factor ablacionado.
EXP["A0_corto"] = dict(EXP["E5"], epocas=EPOCAS_ABLACION, es_pat=PACIENCIA_ABLACION,
                       notas=f"Referencia de ablaciones: E5 con {EPOCAS_ABLACION} épocas máx. y ES {PACIENCIA_ABLACION}")
for k, v in ABL.items():
    EXP[k] = dict(EXP["A0_corto"], **v)

def con_semillas(ids, semillas):
    # Devuelve ids con sufijo _s<semilla> para semillas distintas de la base y registra su config.
    out = []
    for i in ids:
        for s in semillas:
            if s == SEMILLA_BASE:
                out.append(i)
            else:
                nuevo = f"{i}_s{s}"
                EXP[nuevo] = dict(EXP[i], semilla=s)
                out.append(nuevo)
    return out

PRINCIPALES = ["B0", "E1", "E2", "E3", "E4", "E5"] + (["B0_img", "E4_img"] if INCLUIR_PARTICION_IMAGEN else [])
_desconocidas = [a for a in ABLACIONES_ELEGIDAS if a not in ABL]
assert not _desconocidas, f"Ablaciones desconocidas en ABLACIONES_ELEGIDAS: {_desconocidas}"
ABLACIONES = con_semillas(["A0_corto"] + list(ABLACIONES_ELEGIDAS), SEMILLAS_ABLACION) if RUN_ABLACIONES else []

def construir_modelo(c):
    keras.backend.clear_session()
    keras.utils.set_random_seed(c["semilla"])
    aug = [layers.RandomRotation(0.05), layers.RandomZoom(0.10),
           layers.RandomTranslation(height_factor=0.05, width_factor=0.05)]
    if c["aug_contraste"] > 0: aug.append(layers.RandomContrast(c["aug_contraste"]))
    if c["aug_brillo"] > 0:    aug.append(layers.RandomBrightness(c["aug_brillo"], value_range=(0, 255)))
    x_in = layers.Input(shape=(c["img"], c["img"], 3))
    x = keras.Sequential(aug, name="data_augmentation")(x_in)
    x = layers.Rescaling(1. / 255)(x)
    n_conv, usar_bias = (2, False) if c["bloques"] == "doble" else (1, True)
    for f in c["filtros"]:
        for _ in range(n_conv):
            x = layers.Conv2D(f, 3, padding="same", use_bias=usar_bias)(x)
            x = (layers.GroupNormalization(groups=8)(x) if c["norm"] == "gn"
                 else layers.BatchNormalization(momentum=c["bn_momentum"])(x))
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
        if c["drop_esp"] > 0:
            x = layers.SpatialDropout2D(c["drop_esp"])(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(c["drop_densa"])(x)
    return keras.Model(x_in, layers.Dense(len(CLASS_NAMES), activation="softmax")(x), name="CNN")

class Tiempos(keras.callbacks.Callback):
    # Acumula segundos por época en un JSON (sobrevive a desconexiones).
    def __init__(self, ruta):
        super().__init__(); self.ruta = ruta
        self.seg = json.loads(ruta.read_text()) if ruta.exists() else []
    def on_epoch_begin(self, epoch, logs=None): self.t = time.time()
    def on_epoch_end(self, epoch, logs=None):
        self.seg.append(time.time() - self.t); self.ruta.write_text(json.dumps(self.seg))

LOG_CSV = TAB / "experiment_log.csv"
def registrar(fila):
    log = pd.read_csv(LOG_CSV) if LOG_CSV.exists() else pd.DataFrame()
    if len(log) and "id" in log:
        log = log[log["id"] != fila["id"]]
    pd.concat([log, pd.DataFrame([fila])], ignore_index=True).to_csv(LOG_CSV, index=False)

def graficar_curvas(hist, nombre, destino):
    ep, mejor = hist["epoch"] + 1, int(hist["val_loss"].idxmin()) + 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (tr_, va_, tit, yl) in zip(axes, [("loss", "val_loss", "pérdida", "Entropía cruzada"),
                                              ("accuracy", "val_accuracy", "accuracy", "Accuracy")]):
        ax.plot(ep, hist[tr_], label="Entrenamiento"); ax.plot(ep, hist[va_], label="Validación")
        ax.axvline(mejor, color="gray", ls="--", label=f"Menor val_loss: época {mejor}")
        ax.set_title(f"{nombre}: {tit}"); ax.set_xlabel("Época"); ax.set_ylabel(yl); ax.grid(alpha=.3); ax.legend()
    plt.tight_layout(); plt.savefig(destino, dpi=300, bbox_inches="tight"); plt.close(fig)
    return mejor

def graficar_matriz(cm, nombre, destino, extra=""):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=axes[0], cmap="Blues", values_format="d", colorbar=False)
    axes[0].set_title("Conteos")
    ConfusionMatrixDisplay(cm / cm.sum(axis=1, keepdims=True).clip(min=1), display_labels=CLASS_NAMES).plot(
        ax=axes[1], cmap="Blues", values_format=".2f", colorbar=False)
    axes[1].set_title("Normalizada por fila (recall)")
    fig.suptitle(f"{nombre}: matriz de confusión ({extra})")
    plt.tight_layout(); plt.savefig(destino, dpi=300, bbox_inches="tight"); plt.close(fig)

def evaluar_modelo(modelo, tabla, c):
    ds = crear_ds(tabla, img=c["img"], batch=c["batch"])
    probs = modelo.predict(ds, verbose=0)
    y_true, y_pred = tabla["etiqueta"].to_numpy(), probs.argmax(axis=1)
    assert len(probs) == len(tabla)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1))))
    rep = classification_report(y_true, y_pred, labels=ETIQ, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return probs, y_true, y_pred, loss, rep

def correr(id_, forzar=FORZAR):
    c = EXP[id_]; d = RUNS / id_; d.mkdir(parents=True, exist_ok=True)
    marca = d / "completo.json"
    if marca.exists() and not forzar:
        print(f"[{id_}] ya completo → se omite"); return json.loads(marca.read_text())
    tr_, va_, _ = TABLAS[c["particion"]]
    backup, f_hist, f_best = d / "backup", d / "historial.csv", d / "mejor.keras"
    reanudando = backup.exists() and any(backup.iterdir())
    if forzar and not reanudando:
        for f in (f_hist, f_best, d / "tiempos.json"):
            f.unlink(missing_ok=True)
    print(f"\n[{id_}] {'REANUDANDO' if reanudando else 'entrenando'} | {c['notas']}")
    (d / "config.json").write_text(json.dumps(c, indent=2, default=list))

    model = construir_modelo(c)
    train_ds = crear_ds(tr_, c["img"], c["batch"], True, c["semilla"])
    val_ds = crear_ds(va_, c["img"], c["batch"])
    if c["sched"] == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(c["lr"], c["epocas"] * len(train_ds), alpha=0.01)
    else:
        lr = c["lr"]
    opt = (keras.optimizers.AdamW(learning_rate=lr, weight_decay=c["wd"]) if c["opt"] == "adamw"
           else keras.optimizers.Adam(learning_rate=lr))
    model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])
    cw = None
    if c["class_weight"]:
        w = compute_class_weight("balanced", classes=np.array(ETIQ), y=tr_["etiqueta"])
        cw = dict(enumerate(w))
    cbs = [keras.callbacks.BackupAndRestore(backup_dir=str(backup)),
           keras.callbacks.EarlyStopping(monitor="val_loss", patience=c["es_pat"], restore_best_weights=True),
           keras.callbacks.ModelCheckpoint(str(f_best), monitor="val_loss", save_best_only=True),
           keras.callbacks.CSVLogger(str(f_hist), append=reanudando),
           Tiempos(d / "tiempos.json")]
    if c["sched"] == "plateau":
        cbs.insert(2, keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=c["rl_pat"], min_lr=1e-6))
    model.fit(train_ds, validation_data=val_ds, epochs=c["epocas"], callbacks=cbs, class_weight=cw, verbose=2)

    # ---- evaluación del MEJOR checkpoint (menor val_loss) en validación ----
    hist = pd.read_csv(f_hist).drop_duplicates("epoch", keep="last").reset_index(drop=True)
    mejor_ep = graficar_curvas(hist, id_, d / "curvas.png"); i = mejor_ep - 1
    mejor = keras.models.load_model(f_best, compile=False)
    probs, y_true, y_pred, vloss, rep = evaluar_modelo(mejor, va_, c)
    np.savez_compressed(d / "pred_validation.npz", probs=probs, y_true=y_true, y_pred=y_pred,
                        ruta_relativa=va_["ruta_relativa"].to_numpy())
    pd.DataFrame(rep).T.to_csv(d / "reporte_validation.csv")
    cm = confusion_matrix(y_true, y_pred, labels=ETIQ)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(d / "confusion_validation.csv")
    graficar_matriz(cm, id_, d / "confusion_val.png", f"validación, partición {c['particion']}")
    shutil.copy(d / "curvas.png", FIG / f"{id_.lower()}_curvas.png")
    shutil.copy(d / "confusion_val.png", FIG / f"{id_.lower()}_confusion_val.png")

    seg = json.loads((d / "tiempos.json").read_text())
    fila = dict(id=id_, base_id=re.sub(r"_s\d+$", "", id_), fecha=datetime.date.today().isoformat(),
                version_codigo=VERSION_CODIGO, particion=c["particion"], semilla_split=SPLIT_SEED,
                semilla_train=c["semilla"], img=c["img"], batch=c["batch"], bloques=c["bloques"], norm=c["norm"],
                drop_esp=c["drop_esp"], drop_densa=c["drop_densa"], aug_contraste=c["aug_contraste"],
                aug_brillo=c["aug_brillo"], opt=c["opt"], lr=c["lr"], wd=c["wd"], sched=c["sched"],
                class_weight=c["class_weight"], es_pat=c["es_pat"], epocas_max=c["epocas"],
                epocas_corridas=len(hist), mejor_epoca=mejor_ep,
                train_acc=float(hist["accuracy"].iloc[i]), train_loss=float(hist["loss"].iloc[i]),
                val_loss=vloss, val_acc=float(rep["accuracy"]), val_macro_f1=float(rep["macro avg"]["f1-score"]),
                **{f"val_f1_{k}": float(rep[k]["f1-score"]) for k in CLASS_NAMES},
                test_acc=np.nan, test_macro_f1=np.nan, tiempo_min=round(sum(seg) / 60, 1), gpu=GPU, notas=c["notas"])
    registrar(fila); marca.write_text(json.dumps(fila, default=float))
    shutil.rmtree(backup, ignore_errors=True)
    print(f"[{id_}] val_acc={fila['val_acc']:.4f} | F1 macro={fila['val_macro_f1']:.4f} | "
          f"mejor época {mejor_ep}/{len(hist)} | {fila['tiempo_min']} min")
    del model, mejor; keras.backend.clear_session()
    return fila

print("Corridas principales:", PRINCIPALES)
print("Ablaciones:", ABLACIONES)

# ---- bitácora de la sesión y MACs ----

# 9. Bitácora propia de esta sesión (evita choques al correr varias sesiones a la vez)
LOG_CSV = TAB / f"experiment_log_{TAREA}.csv"
print("Bitácora de esta sesión:", LOG_CSV)

def macs_keras(modelo):
    """Multiplicaciones-acumulaciones por imagen (conteo analítico de Conv2D, DepthwiseConv2D y Dense)."""
    tot = 0
    for l in modelo.layers:
        if isinstance(l, keras.Model):
            tot += macs_keras(l); continue
        try:
            if isinstance(l, layers.DepthwiseConv2D):
                h, w_, c_ = l.output.shape[1:4]; k = l.kernel_size; tot += h * w_ * c_ * k[0] * k[1]
            elif isinstance(l, layers.Conv2D):
                h, w_, co = l.output.shape[1:4]; ci = l.input.shape[-1]; k = l.kernel_size; tot += h * w_ * co * ci * k[0] * k[1]
            elif isinstance(l, layers.Dense):
                tot += l.input.shape[-1] * l.units
        except Exception:
            pass
    return int(tot)

# ---- transfer learning ----

# 10. Transfer learning: EfficientNetB0 preentrenada en ImageNet (cabeza congelada → ajuste fino)
EXP["TL_effnetb0"] = cfg(bloques="effnetb0", norm="bn(imagenet)", drop_densa=0.3, aug_contraste=0.2, opt="adam->adamw",
                         lr=1e-3, wd=1e-5, sched="2 fases (const + coseno)", es_pat=6, epocas=28,
                         notas="EfficientNetB0 ImageNet: 8 ép. cabeza (base congelada, Adam 1e-3) + 20 ép. ajuste fino de las últimas 60 capas (AdamW coseno 1e-4)")
EP_CABEZA, EP_FINO, CAPAS_FINO = 8, 20, 60

class GuardarMejor(keras.callbacks.Callback):
    """Guarda el modelo cuando val_loss mejora, con un mejor valor común a las dos fases."""
    def __init__(self, ruta):
        super().__init__(); self.ruta, self.best = ruta, np.inf
    def on_epoch_end(self, epoch, logs=None):
        if logs["val_loss"] < self.best:
            self.best = logs["val_loss"]; self.model.save(self.ruta)

def construir_tl(c):
    keras.backend.clear_session(); keras.utils.set_random_seed(c["semilla"])
    aug = keras.Sequential([layers.RandomRotation(0.05), layers.RandomZoom(0.10),
                            layers.RandomTranslation(height_factor=0.05, width_factor=0.05),
                            layers.RandomContrast(c["aug_contraste"])], name="data_augmentation")
    base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_shape=(c["img"], c["img"], 3), pooling="avg")
    base.trainable = False
    x_in = layers.Input(shape=(c["img"], c["img"], 3))
    x = base(aug(x_in), training=False)          # EfficientNet de Keras espera píxeles 0–255 (normaliza internamente)
    x = layers.Dropout(c["drop_densa"])(x)
    return keras.Model(x_in, layers.Dense(len(CLASS_NAMES), activation="softmax")(x), name="TL_EfficientNetB0"), base

def correr_tl(id_="TL_effnetb0", forzar=FORZAR):
    c = EXP[id_]; d = RUNS / id_; d.mkdir(parents=True, exist_ok=True); marca = d / "completo.json"
    if marca.exists() and not forzar:
        print(f"[{id_}] ya completo → se omite"); return json.loads(marca.read_text())
    for f in ("historial.csv", "mejor.keras", "tiempos.json"):
        (d / f).unlink(missing_ok=True)
    tr_, va_, _ = TABLAS[c["particion"]]
    (d / "config.json").write_text(json.dumps(c, indent=2, default=list))
    model, base = construir_tl(c)
    train_ds, val_ds = crear_ds(tr_, c["img"], c["batch"], True, c["semilla"]), crear_ds(va_, c["img"], c["batch"])
    guardar, f_hist = GuardarMejor(str(d / "mejor.keras")), d / "historial.csv"
    t_cb = Tiempos(d / "tiempos.json")
    print(f"[{id_}] fase 1: cabeza ({EP_CABEZA} ép.)")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EP_CABEZA, verbose=2,
              callbacks=[guardar, keras.callbacks.CSVLogger(str(f_hist)), t_cb])
    print(f"[{id_}] fase 2: ajuste fino de las últimas {CAPAS_FINO} capas ({EP_FINO} ép.)")
    base.trainable = True
    for l in base.layers[:-CAPAS_FINO]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    lr2 = keras.optimizers.schedules.CosineDecay(1e-4, EP_FINO * len(train_ds), alpha=0.01)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr2, weight_decay=c["wd"]),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, initial_epoch=EP_CABEZA, epochs=EP_CABEZA + EP_FINO, verbose=2,
              callbacks=[guardar, keras.callbacks.CSVLogger(str(f_hist), append=True), t_cb,
                         keras.callbacks.EarlyStopping(monitor="val_loss", patience=c["es_pat"], restore_best_weights=True)])
    hist = pd.read_csv(f_hist).drop_duplicates("epoch", keep="last").reset_index(drop=True)
    mejor_ep = graficar_curvas(hist, id_, d / "curvas.png"); i = mejor_ep - 1
    mejor = keras.models.load_model(d / "mejor.keras", compile=False)
    probs, y_true, y_pred, vloss, rep = evaluar_modelo(mejor, va_, c)
    np.savez_compressed(d / "pred_validation.npz", probs=probs, y_true=y_true, y_pred=y_pred,
                        ruta_relativa=va_["ruta_relativa"].to_numpy())
    pd.DataFrame(rep).T.to_csv(d / "reporte_validation.csv")
    cm = confusion_matrix(y_true, y_pred, labels=ETIQ)
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(d / "confusion_validation.csv")
    graficar_matriz(cm, id_, d / "confusion_val.png", f"validación, partición {c['particion']}")
    shutil.copy(d / "curvas.png", FIG / f"{id_.lower()}_curvas.png")
    shutil.copy(d / "confusion_val.png", FIG / f"{id_.lower()}_confusion_val.png")
    seg = json.loads((d / "tiempos.json").read_text())
    fila = dict(id=id_, base_id=id_, fecha=datetime.date.today().isoformat(), version_codigo=VERSION_CODIGO,
                particion=c["particion"], semilla_split=SPLIT_SEED, semilla_train=c["semilla"], img=c["img"], batch=c["batch"],
                bloques=c["bloques"], norm=c["norm"], drop_esp=0.0, drop_densa=c["drop_densa"], aug_contraste=c["aug_contraste"],
                aug_brillo=0.0, opt=c["opt"], lr=c["lr"], wd=c["wd"], sched=c["sched"], class_weight=False, es_pat=c["es_pat"],
                epocas_max=c["epocas"], epocas_corridas=len(hist), mejor_epoca=mejor_ep,
                train_acc=float(hist["accuracy"].iloc[i]), train_loss=float(hist["loss"].iloc[i]),
                val_loss=vloss, val_acc=float(rep["accuracy"]), val_macro_f1=float(rep["macro avg"]["f1-score"]),
                **{f"val_f1_{k}": float(rep[k]["f1-score"]) for k in CLASS_NAMES},
                test_acc=np.nan, test_macro_f1=np.nan, tiempo_min=round(sum(seg) / 60, 1), gpu=GPU, notas=c["notas"])
    registrar(fila); marca.write_text(json.dumps(fila, default=float))
    print(f"[{id_}] val_acc={fila['val_acc']:.4f} | F1 macro={fila['val_macro_f1']:.4f} | mejor época {mejor_ep} | {fila['tiempo_min']} min")
    return fila



# ---- ejecución ----
if ARGS.final:
    # 10. CONSOLIDAR bitácoras, ELEGIR el modelo final SOLO por validación y evaluar en TEST (una vez por modelo)
    import glob
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    logs_ = [pd.read_csv(TAB / "experiment_log.csv")] + [pd.read_csv(f) for f in sorted(glob.glob(str(TAB / "experiment_log_*.csv")))
                                                           if not f.endswith("consolidado.csv")]
    log = pd.concat(logs_, ignore_index=True).drop_duplicates("id", keep="last").reset_index(drop=True)
    log["base_id"] = log["id"].str.replace(r"_s\d+$", "", regex=True)
    faltan = [i for i in ["E3", "E3_s1", "E3_s2", "TL_effnetb0"] if i not in set(log["id"])]
    print("Corridas que faltan (no bloquea, pero el informe las espera):", faltan or "ninguna")
    
    agr = log[log["particion"] == "agrupada"]
    cands = agr[agr["base_id"].isin(["E3", "E4", "E5", "TL_effnetb0"])].groupby("base_id")["val_macro_f1"].agg(["mean", "std", "count"])
    display(cands.round(4))
    FAMILIA = cands["mean"].idxmax()
    FINAL_ID = agr[agr["base_id"] == FAMILIA].sort_values("val_macro_f1", ascending=False)["id"].iloc[0]
    print(f"Modelo final (mayor F1 macro medio de validación): familia {FAMILIA} → checkpoint {FINAL_ID}")
    (OUT / "seleccion_final.json").write_text(json.dumps({"familia": FAMILIA, "checkpoint": FINAL_ID,
        "criterio": "mayor F1 macro de validación (media entre semillas)", "candidatos": cands.round(4).reset_index().to_dict("records")}, indent=2))
    
    A_TEST = [i for i in ["B0", "E1", "E3", "E3_s1", "E3_s2", "E4", "E5", "TL_effnetb0"] if (RUNS / i / "mejor.keras").exists()]
    _, _, test_t = TABLAS["agrupada"]
    def bootstrap(y, p, n=1000, semilla=0):
        rng = np.random.default_rng(semilla); acc, f1 = [], []
        for _ in range(n):
            k = rng.integers(0, len(y), len(y))
            acc.append(accuracy_score(y[k], p[k])); f1.append(f1_score(y[k], p[k], average="macro", labels=ETIQ, zero_division=0))
        return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])
    
    filas_t = []
    for id_ in A_TEST:
        c = EXP.get(id_, EXP.get(re.sub(r"_s\d+$", "", id_), BASE_CFG))   # solo se usan img y batch
        d = RUNS / id_; f_rep = d / "reporte_test.csv"
        mm = keras.models.load_model(d / "mejor.keras", compile=False)
        if f_rep.exists():
            z = np.load(d / "pred_test.npz", allow_pickle=True); yt, yp = z["y_true"], z["y_pred"]
            print(f"[{id_}] test ya evaluado antes → se reutiliza")
        else:
            probs_t, yt, yp, tloss, rep_t = evaluar_modelo(mm, test_t, c)
            np.savez_compressed(d / "pred_test.npz", probs=probs_t, y_true=yt, y_pred=yp, ruta_relativa=test_t["ruta_relativa"].to_numpy())
            pd.DataFrame(rep_t).T.to_csv(f_rep)
        rep_t = classification_report(yt, yp, labels=ETIQ, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        ci_a, ci_f = bootstrap(yt, yp)
        x = tf.zeros((32, c["img"], c["img"], 3)); mm.predict(x, verbose=0); t0 = time.time()
        for _ in range(5): mm.predict(x, verbose=0)
        ms = (time.time() - t0) / (5 * 32) * 1000
        fila_log = log[log["id"] == id_].iloc[0]
        filas_t.append(dict(id=id_, familia=re.sub(r"_s\d+$", "", id_), params=mm.count_params(), macs_M=round(macs_keras(mm) / 1e6, 1),
                            tiempo_entrenamiento_min=fila_log["tiempo_min"], ms_por_imagen=round(ms, 2),
                            val_acc=fila_log["val_acc"], val_macro_f1=fila_log["val_macro_f1"],
                            test_acc=rep_t["accuracy"], test_acc_ic95=f"[{ci_a[0]:.3f}, {ci_a[1]:.3f}]",
                            test_macro_f1=rep_t["macro avg"]["f1-score"], test_f1_ic95=f"[{ci_f[0]:.3f}, {ci_f[1]:.3f}]",
                            **{f"test_f1_{k}": rep_t[k]["f1-score"] for k in CLASS_NAMES}))
        log.loc[log["id"] == id_, ["test_acc", "test_macro_f1"]] = [rep_t["accuracy"], rep_t["macro avg"]["f1-score"]]
        print(f"[{id_}] TEST acc={rep_t['accuracy']:.4f} F1={rep_t['macro avg']['f1-score']:.4f} | {ms:.1f} ms/img")
        del mm; keras.backend.clear_session()
    
    # Random Forest (histograma crudo) en test como baseline clásico
    tr_, va_, _ = TABLAS["agrupada"]
    rf = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(X_raw[tr_["i"]], tr_["etiqueta"])
    prf = rf.predict(X_raw[test_t["i"]]); rrf = classification_report(test_t["etiqueta"], prf, labels=ETIQ, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    ci_a, ci_f = bootstrap(test_t["etiqueta"].to_numpy(), prf)
    filas_t.append(dict(id="RF_histograma", familia="RF_histograma", params=np.nan, macs_M=np.nan, tiempo_entrenamiento_min=np.nan,
                        ms_por_imagen=np.nan, val_acc=np.nan, val_macro_f1=np.nan, test_acc=rrf["accuracy"], test_acc_ic95=f"[{ci_a[0]:.3f}, {ci_a[1]:.3f}]",
                        test_macro_f1=rrf["macro avg"]["f1-score"], test_f1_ic95=f"[{ci_f[0]:.3f}, {ci_f[1]:.3f}]",
                        **{f"test_f1_{k}": rrf[k]["f1-score"] for k in CLASS_NAMES}))
    tab_test = pd.DataFrame(filas_t); tab_test.to_csv(TAB / "tabla_final_test.csv", index=False); display(tab_test.round(3))
    fam = tab_test.groupby("familia", sort=False).agg(n=("id", "count"), val_f1=("val_macro_f1", "mean"), val_f1_sd=("val_macro_f1", "std"),
            test_acc=("test_acc", "mean"), test_acc_sd=("test_acc", "std"), test_f1=("test_macro_f1", "mean"), test_f1_sd=("test_macro_f1", "std"),
            params=("params", "first"), macs_M=("macs_M", "first"), tiempo_min=("tiempo_entrenamiento_min", "mean"), ms_img=("ms_por_imagen", "mean"))
    fam.round(4).to_csv(TAB / "tabla_final_familias.csv"); display(fam.round(3))
    log["commit"] = log.get("version_codigo", pd.Series(["pre-repo"] * len(log))).fillna("pre-repo")
    log.to_csv(TAB / "experiment_log_consolidado.csv", index=False)
    print("Bitácora consolidada:", TAB / "experiment_log_consolidado.csv", "| filas:", len(log))
    # 11. Matriz de confusión, análisis de errores en TEST y figuras del modelo final
    z = np.load(RUNS / FINAL_ID / "pred_test.npz", allow_pickle=True)
    yt, yp, pt = z["y_true"], z["y_pred"], z["probs"]
    graficar_matriz(confusion_matrix(yt, yp, labels=ETIQ), FINAL_ID, FIG / "final_confusion_test.png", "TEST, partición agrupada")
    err = test_t.assign(real=[CLASS_NAMES[i] for i in yt], pred=[CLASS_NAMES[i] for i in yp], conf=pt.max(axis=1))
    err = err[err["real"] != err["pred"]].sort_values("conf", ascending=False)
    err[["ruta_relativa", "vista", "real", "pred", "conf"]].to_csv(TAB / "final_errores_test.csv", index=False)
    pares = err.groupby(["real", "pred"]).size().sort_values(ascending=False).rename("n").reset_index()
    pares["pct_de_la_clase_real"] = (pares["n"] / pares["real"].map(test_t["clase"].value_counts()) * 100).round(1)
    pares.to_csv(TAB / "final_pares_error_test.csv", index=False)
    print(f"{FINAL_ID}: {len(err)} errores de {len(test_t)} en test"); display(pares.head(8))
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
    for ax, (_, r) in zip(axes.ravel(), err.head(10).iterrows()):
        ax.imshow(Image.open(r["ruta_local"]).convert("L"), cmap="gray"); ax.axis("off")
        ax.set_title(f"real: {r['real']}\npred: {r['pred']} ({r['conf']:.2f})", fontsize=9)
    plt.suptitle(f"{FINAL_ID}: 10 errores de test con mayor confianza"); plt.tight_layout()
    plt.savefig(FIG / "final_errores_test_top10.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    for v in ["axial", "coronal"]:
        m = test_t["vista"].to_numpy() == v
        r_ = classification_report(yt[m], yp[m], labels=ETIQ, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        print(f"test vista {v}: n={m.sum()} acc={r_['accuracy']:.3f} F1 macro={r_['macro avg']['f1-score']:.3f}")
        pd.DataFrame(r_).T.to_csv(TAB / f"final_reporte_test_{v}.csv")
    pd.DataFrame(classification_report(yt, yp, labels=ETIQ, target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T.to_csv(TAB / "final_reporte_test.csv")
    # Comparación validación vs test por familia
    f_ = fam.drop(index="RF_histograma", errors="ignore")
    fig, ax = plt.subplots(figsize=(8, 4)); xs = np.arange(len(f_))
    ax.bar(xs - .2, f_["val_f1"], .4, yerr=f_["val_f1_sd"].fillna(0), capsize=3, label="validación")
    ax.bar(xs + .2, f_["test_f1"], .4, yerr=f_["test_f1_sd"].fillna(0), capsize=3, label="test")
    ax.axhline(fam.loc["RF_histograma", "test_f1"], color="gray", ls="--", lw=1, label="RF histograma (test)")
    ax.set_xticks(xs); ax.set_xticklabels(f_.index); ax.set_ylabel("F1 macro"); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title("CNN: F1 macro por modelo, partición agrupada"); plt.tight_layout()
    plt.savefig(FIG / "final_val_vs_test.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    entorno = dict(fecha=datetime.datetime.now().isoformat(timespec="seconds"), gpu=GPU, tensorflow=tf.__version__, keras=keras.__version__,
                   python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, version_codigo=VERSION_CODIGO)
    (OUT / "entorno.json").write_text(json.dumps(entorno, indent=2))
    print("LISTO. Modelo final:", FINAL_ID, "| avísame para redactar el informe.")
elif ARGS.exp == "TL_effnetb0":
    correr_tl()
else:
    for _id in con_semillas([ARGS.exp], [ARGS.seed]):
        correr(_id)
