#!/usr/bin/env bash
# Semillas extra para la mejor configuración (ajusta las flags para que coincidan con tu C1 final).
# La semilla cambia inicialización y orden de batches; el split queda fijo (--split_seed 42).
set -e
for s in 1 2 3 4; do
  python train_rnn.py --run_id "rnn_C1_combined_s$s" --skip_existing --seed $s --split_seed 42 --band gamma \
    --data_root ${DATA_ROOT:-data/EEGIS} --bi --sched cosine --clip 1.0 --label_smoothing 0.1 \
    --aug_noise 0.1 --aug_scale 0.1 --aug_shift 8 --wd 0.01 \
    --changes "BiLSTM+coseno+clip+LS+aug+wd" --notes "repetición de semilla"
done
