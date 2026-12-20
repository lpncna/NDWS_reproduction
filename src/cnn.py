import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import *
from metrics import MaskedAUCPR, masked_weighted_bce

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
CONV, POOLING = 3, 2 # stride not used since matches keras default
LR = 1e-4
DROPOUT = 0.1
# Actually used for training:
EPOCHS, STEPS = 50, 1000
# For debugging:
# EPOCHS, STEPS = 5, 50


def res_block(x, filters, mode, dropout=DROPOUT):
    # long branch
    h = layers.LeakyReLU()(x)
    h = layers.Dropout(dropout)(h)
    if mode == 'maxpool':
        h = layers.MaxPool2D(POOLING)(h)
        h = layers.Conv2D(filters, CONV, padding='same')(h)
    else:
        h = layers.Conv2D(filters, CONV, padding='same')(h)
    h = layers.LeakyReLU()(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Conv2D(filters, CONV, padding='same')(h)
    h = layers.Dropout(dropout)(h)
    # short branch
    if mode == 'maxpool':
        s = layers.MaxPool2D(POOLING)(x)
        s = layers.Conv2D(filters, CONV, padding='same')(s)
    else:
        s = layers.Conv2D(filters, CONV, padding='same')(x)
    s = layers.Dropout(dropout)(s)
    return layers.Add()([h, s])


def autoencoder(in_ch=len(INPUT_FEATURES), size=CROP, dropout=DROPOUT):
    inp = keras.Input((size, size, in_ch))

    # long branch
    h = layers.Conv2D(16, CONV, padding='same')(inp)
    h = layers.LeakyReLU()(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Conv2D(16, CONV, padding='same')(h)
    # short branch
    s = layers.Conv2D(16, CONV, padding='same')(inp)
    s = layers.Dropout(dropout)(s)
    x = layers.Add()([h, s])

    # encoder
    x = res_block(x, 16, 'maxpool', dropout)
    x = res_block(x, 32, 'maxpool', dropout)

    # decoder
    x = layers.UpSampling2D(POOLING)(x)
    x = res_block(x, 32, 'conv', dropout)
    x = layers.UpSampling2D(POOLING)(x)
    x = res_block(x, 16, 'conv', dropout)
    out = layers.Conv2D(1, CONV, padding='same')(x) # logits
    return keras.Model(inp, out, name='fire_autoencoder')

def unet(in_ch=len(INPUT_FEATURES), size=CROP, dropout=DROPOUT):
    inp = keras.Input((size, size, in_ch))

    # long branch
    h = layers.Conv2D(16, CONV, padding='same')(inp)
    h = layers.LeakyReLU()(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Conv2D(16, CONV, padding='same')(h)
    # short branch
    s = layers.Conv2D(16, CONV, padding='same')(inp)
    s = layers.Dropout(dropout)(s)
    d1 = layers.Add()([h, s])

    # encoder
    d2 = res_block(d1, 16, 'maxpool', dropout)
    d3 = res_block(d2, 32, 'maxpool', dropout)

    # decoder
    u2 = layers.UpSampling2D(POOLING)(d3)
    u2 = layers.Concatenate()([u2, d2])
    u2 = res_block(u2, 32, 'conv', dropout)
    u1 = layers.UpSampling2D(POOLING)(u2)
    u1 = layers.Concatenate()([u1, d1])
    u1 = res_block(u1, 16, 'conv', dropout)
    out = layers.Conv2D(1, CONV, padding='same')(u1) # logits
    return keras.Model(inp, out, name='fire_unet')

def train_cnn(train, val, mode='default', dir='cnn.keras'):
    if mode=='default':
        model = autoencoder()
    else:
        model = unet()
    model.compile(optimizer=keras.optimizers.Adam(LR),
                  loss=masked_weighted_bce, metrics=[MaskedAUCPR()],
                  jit_compile=False)

    ckpt = keras.callbacks.ModelCheckpoint(dir, monitor='val_auc_pr', mode='max', save_best_only=True)
    hist = model.fit(train, validation_data=val, epochs=EPOCHS,
                     steps_per_epoch=STEPS, callbacks=[ckpt])
