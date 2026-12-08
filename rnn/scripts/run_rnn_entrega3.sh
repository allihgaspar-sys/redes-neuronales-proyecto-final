#!/usr/bin/env bash
# Entrega 3, línea RNN: los mismos comandos que ejecuta notebooks/RNN_entrega3.ipynb.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--batch 64 --epochs 200 --patience 40 --monitor val_f1 --seed 42 --split_seed 42 --skip_existing"
BP3="--feature bandpower --cell gru --bi --pool attn"
run() { local id=$1; shift; python train_rnn.py --run_id "rnn_$id" $COMMON "$@"; }

run F0_fix_lstm      --band gamma                         --changes "baseline LSTM(64,32) + entrenamiento corregido"
run F1_bp_lstm       --feature bandpower                  --changes "F0 + log-potencia por banda (70x15)"
run F2_bp_bigru      --feature bandpower --cell gru --bi  --changes "F1 + BiGRU"
run F3_bp_bigru_attn $BP3                                 --changes "F2 + pooling por atención"
run F4_crnn_all      --band all --arch crnn --cell gru --bi --pool attn   --changes "CRNN, 5 bandas"
run F5_crnn_gamma    --band gamma --arch crnn --cell gru --bi --pool attn --changes "CRNN, banda gamma"
run F6_bp_reg        $BP3 --wd 0.01 --label_smoothing 0.1 --sched cosine --clip 1.0 --changes "F3 + regularización"
run F7_bp_aug        $BP3 --aug_noise 0.1 --aug_scale 0.1 --aug_shift 1   --changes "F3 + aumento"
run F8_bp_lr3e4      $BP3 --lr 3e-4                       --changes "F3 con lr 3e-4"
run F9_bp_wide       $BP3 --hidden 128,64 --dropout 0.5   --changes "F3 con 128,64 y dropout 0.5"

# Mejor por F1 de validación (F3): semillas extra y control con partición aleatoria
run F3_bp_bigru_attn_s1 $BP3 --seed 1 --changes "F3, semilla 1"
run F3_bp_bigru_attn_s2 $BP3 --seed 2 --changes "F3, semilla 2"
run R1_leaky_best       $BP3 --split random --changes "F3 con partición aleatoria (con fuga)"

python analyze.py
