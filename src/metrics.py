import tensorflow as tf
from tensorflow import keras

from config import *


def masked_weighted_bce(y_true, logits):
    mask = tf.cast(y_true >= 0, tf.float32)
    y = tf.clip_by_value(y_true, 0., 1.)
    loss = tf.nn.weighted_cross_entropy_with_logits(labels=y, logits=logits, pos_weight=FIRE_WEIGHT)
    return tf.reduce_sum(loss * mask) / (tf.reduce_sum(mask) + 1e-8)

class MaskedAUCPR(keras.metrics.AUC):
    def __init__(self, name='auc_pr', **kw):
        kw.pop('curve', None)
        super().__init__(curve='PR', name=name, **kw)
    def update_state(self, y_true, y_pred, sample_weight):
        mask = tf.cast(y_true >= 0, tf.float32)
        return super().update_state(tf.clip_by_value(y_true, 0., 1.), tf.sigmoid(y_pred), sample_weight=mask)
