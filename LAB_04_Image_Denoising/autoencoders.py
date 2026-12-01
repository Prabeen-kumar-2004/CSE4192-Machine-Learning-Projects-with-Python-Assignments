import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

@keras.utils.register_keras_serializable(package='Lab04')
class ContractiveDense(layers.Layer):
    def __init__(self, units, lam=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.units, self.lam = units, lam
    def build(self, input_shape):
        self.kernel = self.add_weight(name='kernel', shape=(input_shape[-1], self.units), initializer='glorot_uniform')
        self.bias = self.add_weight(name='bias', shape=(self.units,), initializer='zeros')
    def call(self, x):
        h = tf.sigmoid(tf.matmul(x, self.kernel) + self.bias)
        penalty = tf.reduce_mean(tf.reduce_sum(tf.square(h*(1-h))*tf.reduce_sum(tf.square(self.kernel), axis=0), axis=1))
        self.add_loss(self.lam*penalty)
        return h
    def get_config(self):
        return {**super().get_config(), 'units': self.units, 'lam': self.lam}

def build_dense(widths, latent, name, sparse=False, denoising=False, contractive=False):
    inp = keras.Input((784,))
    x = inp
    if denoising:
        x = layers.Dropout(.1)(x)
        x = layers.GaussianNoise(.1)(x)
    for n in widths:
        x = layers.Dense(n, activation='relu')(x)
    if contractive:
        x = ContractiveDense(latent, name='latent')(x)
    else:
        x = layers.Dense(latent, activation='relu', name='latent', activity_regularizer=regularizers.l1(1e-4) if sparse else None)(x)
    for n in reversed(widths):
        x = layers.Dense(n, activation='relu')(x)
    return keras.Model(inp, layers.Dense(784, activation='sigmoid')(x), name=name)

def build_undercomplete(latent=32):
    return build_dense([256,128], latent, 'Undercomplete_AE')

def build_sparse(latent=128):
    return build_dense([256], latent, 'Sparse_AE', sparse=True)

def build_denoising(latent=32):
    return build_dense([512,256], latent, 'Denoising_AE', denoising=True)

def build_contractive(latent=32):
    return build_dense([256], latent, 'Contractive_AE', contractive=True)

def build_conv(latent=None):
    inp = keras.Input((28,28,1))
    x = layers.Conv2D(32,3,activation='relu',padding='same')(inp)
    x = layers.MaxPooling2D(2,padding='same')(x)
    x = layers.Conv2D(64,3,activation='relu',padding='same')(x)
    x = layers.MaxPooling2D(2,padding='same')(x)
    if latent is None:
        x = layers.Conv2D(8,3,activation='relu',padding='same',name='latent')(x)
    else:
        x = layers.Dense(latent,activation='relu',name='latent')(layers.Flatten()(x))
        x = layers.Reshape((7,7,64))(layers.Dense(7*7*64,activation='relu')(x))
    x = layers.Conv2D(64,3,activation='relu',padding='same')(x)
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(32,3,activation='relu',padding='same')(x)
    x = layers.UpSampling2D(2)(x)
    return keras.Model(inp,layers.Conv2D(1,3,activation='sigmoid',padding='same')(x),name='Convolutional_AE')

BUILDERS = {'Undercomplete':build_undercomplete,'Sparse':build_sparse,'Denoising':build_denoising,'Convolutional':build_conv,'Contractive':build_contractive}
