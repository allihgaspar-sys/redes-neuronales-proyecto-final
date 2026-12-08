#!/usr/bin/env bash
# Experimentos RNN de la Entrega 2 (14 corridas). Baseline = hiperparámetros de la Entrega 1.
# Todas: banda gamma, semilla 42, split por ventana de 8 s (split_seed 42), salvo indicación.
# Reanudable: las corridas ya presentes en logs/experiment_log.csv se omiten (FORCE=1 las repite).
set -e
SKIP="--skip_existing"; [ -n "$FORCE" ] && SKIP=""
COMMON="--seed 42 --split_seed 42 --band gamma --data_root ${DATA_ROOT:-data/EEGIS} $SKIP"
run() { id=$1; shift; python train_rnn.py --run_id "rnn_$id" $COMMON "$@"; }

# --- referencias -------------------------------------------------------------
run R0_leaky        --split random --changes "Protocolo E1: split aleatorio (con fuga)" \
                    --notes "chunks solapados en train y test"
run A0_baseline     --changes "baseline LSTM(64,32)" --notes "arquitectura E1, split sin fuga"

# --- arquitectura / regularización (un cambio a la vez) ----------------------
run A1_bilstm       --bi                          --changes "+Bidireccional"
run A2_gru          --cell gru                    --changes "LSTM->GRU"
run A3_meanpool     --pool mean                   --changes "+mean pooling temporal"
run A4_wider        --hidden 128,64               --changes "hidden 64,32 -> 128,64"
run A5_dropout5     --dropout 0.5                 --changes "dropout 0.3 -> 0.5"

# --- mejoras de entrenamiento -----------------------------------------------
run T1_adamw        --wd 0.01                     --changes "+AdamW (wd 1e-2)"
run T2_cosine       --sched cosine                --changes "+scheduler coseno"
run T3_clip         --clip 1.0                    --changes "+gradient clipping 1.0"
run T4_labelsmooth  --label_smoothing 0.1         --changes "+label smoothing 0.1"
run T5_augment      --aug_noise 0.1 --aug_scale 0.1 --aug_shift 8 --changes "+augmentation (ruido/escala/shift)"

# --- representación de entrada ----------------------------------------------
run B1_raw          --band raw --demean           --changes "banda gamma -> raw (sin media)"
run B2_allbands     --band all                    --changes "banda gamma -> 5 bandas (70 canales)"

# --- combinación: EDÍTALA tras ver la tabla de ablaciones (deja solo lo que mejoró) --
run C1_combined     --bi --sched cosine --clip 1.0 --label_smoothing 0.1 \
                    --aug_noise 0.1 --aug_scale 0.1 --aug_shift 8 --wd 0.01 \
                    --changes "BiLSTM+coseno+clip+LS+aug+wd"
