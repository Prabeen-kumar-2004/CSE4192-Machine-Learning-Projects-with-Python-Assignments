import numpy as np
from tensorflow import keras
from sklearn.model_selection import train_test_split

def load_data():
    (x,y),(test,_) = keras.datasets.mnist.load_data()
    x = x.astype('float32')/255
    test = test.astype('float32')/255
    train,val = train_test_split(x,test_size=.1,random_state=42,stratify=y)
    return train,val,test,y

def add_noise(x, factor, seed):
    return np.clip(x+factor*np.random.default_rng(seed).normal(size=x.shape),0,1).astype('float32')

def fmt(x,name):
    return x.reshape(-1,28,28,1) if name=='Convolutional' else x.reshape(-1,784)
