"""Keras architectures of the baseline AE and L1-finetuned AE."""
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

W = H = 128


def residual_block(input_tensor, filters, kernel_size=(3, 3), strides=1):
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)
    if input_tensor.shape[-1] != filters:
        skip = layers.Conv2D(filters, (1, 1), strides=strides, padding='same')(input_tensor)
        skip = layers.BatchNormalization()(skip)
    else:
        skip = input_tensor
    x = layers.Add()([x, skip])
    return layers.Activation('relu')(x)


def build_ae(b, n1=128, n2=32, n3=16):
    """Baseline AE graph (with the quantization-noise branch used in training)."""
    inp = layers.Input(shape=(W, H, 3))
    x = layers.Conv2D(n1, (7, 7), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = residual_block(x, n1, (5, 5))
    x = layers.AveragePooling2D((2, 2), padding='same')(x)
    x = residual_block(x, n2, (5, 5))
    x = layers.AveragePooling2D((2, 2), padding='same')(x)
    x = residual_block(x, n3, (3, 3))
    enc = layers.AveragePooling2D((2, 2), padding='same')(x)
    m = tf.reduce_max(enc)
    noise = tf.random.uniform(tf.shape(enc), -1.0 / (2 ** (b + 1)), 1.0 / (2 ** (b + 1)))
    dec_in = enc + m * noise
    y = layers.UpSampling2D((2, 2))(dec_in)
    y = layers.Conv2D(n3, (3, 3), padding='same')(y)
    y = layers.BatchNormalization()(y); y = layers.Activation('relu')(y)
    y = layers.UpSampling2D((2, 2))(y)
    y = layers.Conv2D(n2, (5, 5), padding='same')(y)
    y = layers.BatchNormalization()(y); y = layers.Activation('relu')(y)
    y = layers.UpSampling2D((2, 2))(y)
    y = layers.Conv2D(n1, (7, 7), padding='same')(y)
    y = layers.BatchNormalization()(y); y = layers.Activation('relu')(y)
    out = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same')(y)
    return Model(inp, enc), Model(dec_in, out), Model(inp, out)


