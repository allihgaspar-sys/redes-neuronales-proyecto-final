# Redes convolucionales y recurrentes con evaluación sin fuga de datos

Proyecto final de **MCI16-415 Redes Neuronales y Aprendizaje Profundo** (Maestría en Inteligencia Artificial).

| Línea | Problema | Datos | Modelo final | Resultado en prueba (una sola evaluación) |
|---|---|---|---|---|
| **CNN** | Clasificación de cortes de TC renal: cyst, normal, stone, tumor | 10 531 imágenes únicas, partición agrupada por casi-duplicados | E3: CNN de 4 bloques con doble convolución y BatchNorm | Exactitud 0.876 (IC 95 % [0.862, 0.890]), F1 macro 0.876 |
| **RNN** | Habla imaginada en EEG, 9 clases (azar 0.111) | EEGIS: 4 044 fragmentos de 1 s, partición por ventana de 8 s | BiGRU + atención sobre log-potencia por banda | Exactitud 0.105 ± 0.010, F1 macro 0.103 ± 0.010 (3 semillas): nivel de azar |

El hallazgo común es que la **partición aleatoria infla las métricas** en ambos conjuntos: los cortes de TC casi idénticos y los fragmentos de EEG solapados quedaban a ambos lados de la partición. Todas las cifras de este repositorio usan particiones sin muestras compartidas y el conjunto de prueba se evaluó una sola vez, después de elegir el modelo con validación.

El informe técnico completo está en [`report/informe_final.pdf`](report/informe_final.pdf). Las tarjetas de modelo están en [`cnn/MODEL_CARD.md`](cnn/MODEL_CARD.md) y [`rnn/MODEL_CARD.md`](rnn/MODEL_CARD.md), y la bitácora de experimentos en [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

## Estructura

```
.
├── README.md                 este archivo
├── requirements.txt          dependencias (versiones exactas usadas en cnn/results/entorno.json)
├── EXPERIMENT_LOG.md         bitácora consolidada de ambas líneas
├── cnn/
│   ├── train_cnn.py          entrenamiento, transfer learning y evaluación final (script)
│   ├── make_cnn_tables.py    tablas LaTeX y macros del informe
│   ├── MODEL_CARD.md
│   ├── notebooks/            cuadernos de Colab (entrega 2 y entrega 3)
│   └── results/              tablas CSV, figuras, particiones, selección del modelo, configuraciones e historiales por corrida
├── rnn/
│   ├── common.py             semillas, particiones, bucle de entrenamiento, evaluación y bitácora
│   ├── data_eeg.py           lectura de EEGIS, caché y rasgos de potencia por banda
│   ├── train_rnn.py          modelos LSTM/GRU/CRNN y entrenamiento
│   ├── analyze.py            tablas y figuras del informe
│   ├── scripts/              comandos exactos de cada entrega
│   ├── MODEL_CARD.md
│   ├── notebooks/
│   ├── logs/                 experiment_log.csv (32 corridas) y resúmenes
│   ├── runs/                 configuración, historial, predicciones y checkpoint de los modelos finales
│   └── figures/
└── report/                   main.tex, figuras, tablas generadas e informe_final.pdf
```

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Todo el trabajo se ejecutó en Google Colab con GPU (T4/L4). Los cuadernos de `*/notebooks/` hacen lo mismo que los scripts y montan Google Drive.

## Reproducir la línea RNN

1. Descargar EEGIS de Mendeley Data (<https://data.mendeley.com/datasets/73g4fw884c/1>) y descomprimirlo en `rnn/data/EEGIS/` (debe contener `raw/`, `delta/`, …, `gamma/`).
2. Verificar la estructura de ventanas y construir la caché:

```bash
cd rnn
python data_eeg.py --data_root data/EEGIS --check --build_cache
```

3. Entrenar el modelo final con las tres semillas y el control con fuga:

```bash
for s in 42 1 2; do
  python train_rnn.py --run_id rnn_F3_bp_bigru_attn$([ $s = 42 ] || echo _s$s) --seed $s \
    --batch 64 --epochs 200 --patience 40 --monitor val_f1 --split_seed 42 \
    --feature bandpower --cell gru --bi --pool attn
done
python train_rnn.py --run_id rnn_R1_leaky_best --split random --batch 64 --epochs 200 --patience 40 \
  --monitor val_f1 --feature bandpower --cell gru --bi --pool attn
```

4. Todas las corridas de la entrega 3: `bash scripts/run_rnn_entrega3.sh`. Las de la entrega 2: `bash scripts/run_rnn_ablations.sh` y `bash scripts/run_rnn_seeds.sh`.
5. Tablas y figuras: `python analyze.py` (escribe `report/generated/` y `figures/`).

Cada corrida escribe `runs/<id>/{config.json, history.json, preds.npz, best.pt}` y una fila en `logs/experiment_log.csv`. La columna `commit` guarda `code-<hash>`: los primeros 8 caracteres del SHA-256 de `common.py`, `data_eeg.py` y `train_rnn.py`, así cada fila queda ligada al código exacto que la produjo.

## Reproducir la línea CNN

1. Colocar el conjunto de TC renal en `<BASE>/dataset/` con las subcarpetas `cyst/ normal/ stone/ tumor/`.
2. Copiar `cnn/results/particiones.csv` a `<BASE>/resultados_finales/particiones.csv` para usar exactamente la misma partición agrupada (si no existe, el script la recalcula con semilla 42).
3. Entrenar y evaluar:

```bash
cd cnn
python train_cnn.py --base_dir <BASE> --exp E3 --seed 42
python train_cnn.py --base_dir <BASE> --exp E3 --seed 1
python train_cnn.py --base_dir <BASE> --exp E3 --seed 2
python train_cnn.py --base_dir <BASE> --exp TL_effnetb0
python train_cnn.py --base_dir <BASE> --final          # elige por validación y evalúa en prueba una sola vez
python make_cnn_tables.py --tab <BASE>/resultados_finales/tablas \
       --sel <BASE>/resultados_finales/seleccion_final.json --out ../report/generated
```

Otros experimentos: `--exp B0|E1|E2|E4|E5|A0_corto|A1_batchnorm|A2_sin_fotometrico|A3_lr_constante`. Cada corrida guarda en `resultados_finales/corridas/<id>/` el modelo (`mejor.keras`), el historial, la configuración, los tiempos por época y las predicciones, y añade una fila a la bitácora.

En Colab, el orden equivalente es: `CNN_entrega2_DEFINITIVO` (limpieza, partición y modelos de la entrega 2), `CNN_entrega3_semilla1`, `CNN_entrega3_semilla2`, `CNN_entrega3_transfer` y, al final, `CNN_entrega3_FINAL_test`.

## Checkpoints

| Modelo | Ruta |
|---|---|
| CNN final | `cnn/results/corridas/E3/mejor.keras` |
| CNN, todas las corridas | Google Drive: `PF_NN_CNN_R/resultados_finales/corridas/<id>/mejor.keras` |
| RNN final (3 semillas) y control con fuga | `rnn/runs/rnn_F3_bp_bigru_attn*/best.pt`, `rnn/runs/rnn_R1_leaky_best/best.pt` |
| RNN, todas las corridas | Google Drive: `PF_NN_RNN_R/runs/<id>/best.pt` |

## Lista de reproducibilidad

- [x] `requirements.txt` y versiones exactas del entorno (`cnn/results/entorno.json`)
- [x] Scripts `cnn/train_cnn.py` y `rnn/train_rnn.py` con semilla fija y kernels deterministas
- [x] Preparación de datos automatizada: deduplicación por hash, agrupamiento de casi-duplicados y partición (CNN); verificación de ventanas y caché (RNN)
- [x] Particiones guardadas (`cnn/results/particiones.csv`; la de la RNN es determinista con `--split_seed 42`)
- [x] Checkpoints y rutas documentadas
- [x] Comandos exactos en este README
- [x] Bitácora con fecha, versión del código, semilla, hiperparámetros, métricas y tiempo por corrida

## Datos y licencias

- EEGIS: Lara Arellano, E., Takacs, A., & Rodríguez-Reséndiz, J. *EEGIS: Electroencephalogram imagined speech dataset*. Mendeley Data.
- TC renal: Islam, M. N. et al. (2022). *Scientific Reports, 12*, 11440.

Los datos no se redistribuyen en este repositorio; consulte la licencia de cada fuente.
