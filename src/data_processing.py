import glob
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import *

FEATURE_SPEC = {k: tf.io.FixedLenFeature([TILE * TILE], tf.float32)
                for k in INPUT_FEATURES + OUTPUT_FEATURES}

def parse_example(serialized):
    ex = tf.io.parse_single_example(serialized, FEATURE_SPEC)
    x = tf.stack([tf.reshape(ex[k], (TILE, TILE)) for k in INPUT_FEATURES], axis=-1)
    y = tf.reshape(ex['FireMask'], (TILE, TILE, 1))
    return x, y

def get_dataset(split):
    files = sorted(glob.glob(str(Path(DATA_DIR) / f"next_day_wildfire_spread_{split}_*.tfrecord")))
    return tf.data.TFRecordDataset(files).map(parse_example)

def compute_stats(ds):
    X = np.stack([x for x, _ in ds.as_numpy_iterator()])
    stats = {}
    for i, name in enumerate(INPUT_FEATURES):
        if name == 'PrevFireMask':
            continue
        v = X[..., i].ravel()
        v = v[np.isfinite(v)]
        lo, hi = np.percentile(v, [0.1, 99.9])
        lo, hi = max(lo, CLIP_BORDERS[name][0]), min(hi, CLIP_BORDERS[name][1])
        vc = np.clip(v, lo, hi)
        stats[name] = {'lo': float(lo), 'hi': float(hi), 'mean': float(vc.mean()), 'std': float(vc.std() + 1e-8)}
    return stats

def normalize(x, y, borders):
    lo, hi, mu, sd, cont = borders
    x_clipped = tf.clip_by_value(x, lo, hi)
    x_normalized = (x_clipped - mu) / sd
    x = tf.where(cont, x_normalized, x)
    tf.debugging.assert_all_finite(x, message="NaN or Inf values present")
    return x, y

def augment(x, y):
    xy = tf.concat([x, y], axis=-1)
    xy = tf.image.random_crop(xy, (CROP, CROP, len(INPUT_FEATURES) + 1))
    xy = tf.image.random_flip_left_right(xy)
    xy = tf.image.random_flip_up_down(xy)
    xy = tf.image.rot90(xy, k=tf.random.uniform([], 0, 4, tf.int32))
    return xy[..., :len(INPUT_FEATURES)], xy[..., len(INPUT_FEATURES):]

def center_crop(x, y, crop=CROP):
    start = (TILE - crop) // 2
    end = start + crop
    return x[start:end, start:end], y[start:end, start:end]

def get_borders(stats):
    lo  = tf.constant([stats[k]['lo']   if k in stats else -1. for k in INPUT_FEATURES])
    hi  = tf.constant([stats[k]['hi']   if k in stats else 1. for k in INPUT_FEATURES])
    mu  = tf.constant([stats[k]['mean'] if k in stats else 0. for k in INPUT_FEATURES])
    sd  = tf.constant([stats[k]['std']  if k in stats else 1. for k in INPUT_FEATURES])
    cont = tf.constant([k in stats for k in INPUT_FEATURES])
    return lo, hi, mu, sd, cont

def make_3d_ds(raw_ds, stats, training_mode, shuffle_buf=SHUFFLE_BUFF, batch_size=BATCH_SIZE):
    borders = get_borders(stats)
    ds = raw_ds.map(lambda x, y: normalize(x, y, borders=borders))
    if training_mode:
        ds = ds.shuffle(shuffle_buf, seed=SEED).repeat()
        ds = ds.map(augment)
    else:
        ds = ds.map(center_crop)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def prepare_3d_data(batch_size=BATCH_SIZE):

    train_raw, val_raw, test_raw = get_dataset('train'), get_dataset('eval'), get_dataset('test')
    stats = compute_stats(train_raw)

    # print(stats) returns:
    # {'elevation': {'lo': 0.0, 'hi': 3536.0, 'mean': 896.4425261283766, 'std': 842.186729073413},
    #  'pdsi': {'lo': -6.055873533248901, 'hi': 6.743183135986328, 'mean': -0.7730552934547953, 'std': 2.4374299120081826},
    #  'NDVI': {'lo': -3826.0, 'hi': 9282.0, 'mean': 5351.794150832976, 'std': 2179.28237384207},
    #  'pr': {'lo': 0.0, 'hi': 19.242182199478265, 'mean': 0.31885023874721313, 'std': 1.4392594755132475},
    #  'sph': {'lo': 0.0, 'hi': 0.019478965550661087, 'mean': 0.006525984623102664, 'std': 0.003733996933178604},
    #  'th': {'lo': 0.0, 'hi': 360.0, 'mean': 199.42552351270518, 'std': 71.58464733188782},
    #  'tmmn': {'lo': 243.2, 'hi': 299.6313171386719, 'mean': 282.73665243921755, 'std': 7.589428587346287},
    #  'tmmx': {'lo': 243.2, 'hi': 317.3868713378906, 'mean': 298.60114293132403, 'std': 8.123299801942615},
    #  'vs': {'lo': 0.0, 'hi': 9.736795587539717, 'mean': 3.6270096837774592, 'std': 1.3026397839205353},
    #  'erc': {'lo': 0.0, 'hi': 109.92542266845703, 'mean': 53.46836620070865, 'std': 25.083875241643227},
    #  'population': {'lo': 0.0, 'hi': 2935.7548828125, 'mean': 29.35664193715057, 'std': 190.02557422835187}}

    train = make_3d_ds(train_raw, stats, True, batch_size=batch_size)
    val = make_3d_ds(val_raw, stats, False, batch_size=batch_size)
    test = make_3d_ds(test_raw, stats, False, batch_size=batch_size)
    return train, val, test

def neighborhood_features(X):
    N, H, W, C = X.shape
    feats = [X[:, dy:H - 2 + dy, dx:W - 2 + dx, :] for dy in range(3) for dx in range(3)]
    return np.concatenate(feats, axis=-1)

def make_2d_ds(raw_ds, stats, n_max=None, crop=False, balance=False):
    rng = np.random.default_rng(SEED)
    borders = get_borders(stats)
    ds = raw_ds.map(lambda x, y: normalize(x, y, borders=borders))
    if crop:
        ds = ds.map(lambda x, y: center_crop(x, y, crop=CROP+2))
    if n_max:
        ds = ds.shuffle(SHUFFLE_BUFF, seed=SEED).take(n_max)
    xs, ys = zip(*ds.as_numpy_iterator())
    X, Y = np.stack(xs), np.stack(ys)
    F = neighborhood_features(X).reshape(-1, X.shape[-1] * 9)
    y = Y[:, 1:-1, 1:-1, 0].reshape(-1)
    keep = y >= 0
    F, y = F[keep], y[keep].astype(int)
    if balance:
        pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
        neg = rng.choice(neg, size=min(len(pos), len(neg)), replace=False)   # ~1:1
        idx = np.concatenate([pos, neg]); rng.shuffle(idx)
        F, y = F[idx], y[idx]
    return F, y

def prepare_2d_data():

    train_raw, val_raw, test_raw = get_dataset('train'), get_dataset('eval'), get_dataset('test')
    stats = compute_stats(train_raw)

    # train = make_2d_ds(train_raw, stats, n_max=3000, balance=True)
    train = make_2d_ds(train_raw, stats, n_max=3000)
    val = make_2d_ds(val_raw, stats, crop=True)
    test = make_2d_ds(test_raw, stats, crop=True)

    return train, val, test
