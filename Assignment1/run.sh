#!/usr/bin/env bash
python train.py --use_augment --activation relu --optimizer sgd --lr 0.1 --batch_size 128 --epochs 30 --momentum 0.9 --weight_decay 5e-4 --seed 42
