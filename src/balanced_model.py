"""Source-code hyperparameters, not an assertion of historical-run provenance."""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
class FocalLoss(tf.keras.losses.Loss):

    def __init__(self, gamma=1.8, alpha=None, **kwargs):
        """
        平衡版Focal Loss：下调label2权重，兼顾三类
        :param gamma: 聚焦参数从2.0下调到1.8（降低对难样本的聚焦强度）
        :param alpha: 类别权重列表 [label0, label1, label2]
        """
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        ce = -y_true * tf.math.log(y_pred)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal_weight = tf.math.pow(1 - p_t, self.gamma)
        if self.alpha is not None:
            alpha_t = tf.reduce_sum(y_true * self.alpha, axis=-1, keepdims=True)
            ce = alpha_t * ce
        loss = focal_weight * ce
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))

def build_dnn_model(input_dim: int, num_classes: int, task_key: str) -> tf.keras.Model:
    """优化后的模型：保留label2区分能力，兼顾label0/1"""
    model = Sequential(name=f'DNN_{task_key}_3Class_Balanced')
    model.add(Dense(704, activation='relu', input_shape=(input_dim,), kernel_initializer='he_normal', kernel_regularizer=l2(8e-05)))
    model.add(BatchNormalization())
    model.add(Dropout(0.38))
    model.add(Dense(368, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(8e-05)))
    model.add(BatchNormalization())
    model.add(Dropout(0.38))
    model.add(Dense(160, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(8e-05)))
    model.add(Dense(num_classes, activation='softmax'))
    optimizer = Adam(learning_rate=0.00022, clipnorm=1.0, beta_1=0.9, beta_2=0.999, epsilon=1e-07)
    loss_fn = FocalLoss(gamma=2, alpha=[0.2, 0.5, 0.45])
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])
    return model
