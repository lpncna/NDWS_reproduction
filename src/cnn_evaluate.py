import json
from pathlib import Path
from typing import Annotated

import numpy as np
import tensorflow as tf
import typer
from sklearn.metrics import average_precision_score, precision_score, recall_score
from tensorflow import keras

from cnn import train_cnn
from config import *
from data_processing import prepare_3d_data
from metrics import MaskedAUCPR, masked_weighted_bce


def collect(ds, predict_func):
    etals, preds = [], []
    for inp, outp in ds:
        preds.append(predict_func(inp).numpy().ravel())
        etals.append(outp.numpy().ravel())
    etal, pred = np.concatenate(etals), np.concatenate(preds)
    mask = (etal >= 0) & (pred >= 0) # mask that drops cells that have -1 as either correct or predicted answer,
                                     # the second can happen during "Persistence" model evaluation
    return etal[mask].astype(int), pred[mask]

def report(etal, pred, threshold=0.5, name=''):
    result = {'model': name, 'auc_pr': average_precision_score(etal, pred), # sklearn:
                                                          # "AP summarizes a precision-recall curve as the weighted mean of precisions achieved at each threshold,
                                                          # with the increase in recall from the previous threshold used as the weight"

               'precision': precision_score(etal, pred >= threshold, zero_division=0),
               'recall': recall_score(etal, pred >= threshold)}
    print({k: (round(v * 100, 1) if isinstance(v, float) else v) for k, v in result.items()})
    return result

def main(
    no_train: Annotated[bool, typer.Option("--no-train")] = False,
    batch_size: Annotated[int, typer.Option("--batch-size")] = 64,
    mode: Annotated[str, typer.Option("--mode")] = 'default',
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path(OUT_DIR),
):
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = prepare_3d_data(batch_size=batch_size)

    dir_stem = out_dir / f'cnn_{mode}_{batch_size}'
    model_dir = out_dir / f'cnn_{mode}_{batch_size}.keras'

    if not no_train:
        train_cnn(train, val, mode=mode, dir=model_dir)

    best = keras.models.load_model(model_dir, custom_objects={'masked_weighted_bce': masked_weighted_bce, 'MaskedAUCPR': MaskedAUCPR()})
    etal, pred = collect(test, lambda x: tf.sigmoid(best(x, training=False)))
    res_nn = report(etal, pred, name=f'CNN_{mode}_{batch_size}')

    with open(f'{dir_stem}_metrics.json', 'w', encoding="utf-8") as f:
        json.dump([res_nn], f, ensure_ascii=False)


if __name__ == "__main__":
    typer.run(main)
