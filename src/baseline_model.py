"""Baseline network extracted from source; contains no trained parameters."""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
def build_dnn_model(input_dim: int, num_classes: int, task_key: str) -> tf.keras.Model:
    """构建优化的DNN模型"""
    model = Sequential(name=f'DNN_{task_key}_3Class')
    model.add(Dense(512, activation='relu', input_shape=(input_dim,), kernel_initializer='he_normal', kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))
    model.add(Dense(256, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))
    model.add(Dense(128, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(0.0001)))
    model.add(Dense(num_classes, activation='softmax'))
    optimizer = Adam(learning_rate=0.0005, clipnorm=1.0, beta_1=0.9, beta_2=0.999, epsilon=1e-07)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    return model
