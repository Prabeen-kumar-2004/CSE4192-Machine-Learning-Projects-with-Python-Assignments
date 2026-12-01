from pathlib import Path
import time
import numpy as np
from PIL import Image
import gradio as gr
from tensorflow import keras
import autoencoders  # register custom layer
from data_preprocessing import add_noise, fmt

OUT=Path('artifacts')

def denoise(img, add_gaussian, factor):
    if img is None: raise gr.Error('Upload an image first.')
    if not (OUT/'best_model.txt').exists(): raise gr.Error('Train the models with python main.py first.')
    name=(OUT/'best_model.txt').read_text().strip()
    model=keras.models.load_model(OUT/f'{name}.keras',compile=False)
    x=np.asarray(Image.fromarray(img.astype('uint8')).convert('L').resize((28,28)),dtype='float32')[None]/255
    if x.mean()>.5: x=1-x
    noisy=add_noise(x,factor,int(time.time())) if add_gaussian else x
    pred=model.predict(fmt(noisy,name),verbose=0).reshape(28,28)
    def up(a): return (np.kron(a.reshape(28,28),np.ones((8,8)))*255).clip(0,255).astype('uint8')
    return up(noisy),up(pred)

if __name__=='__main__':
    gr.Interface(fn=denoise,inputs=[gr.Image(label='Upload digit'),gr.Checkbox(value=True,label='Add Gaussian noise first'),gr.Slider(0,.6,value=.3,label='Noise factor')],outputs=[gr.Image(label='Noisy input'),gr.Image(label='Denoised output')],title='MNIST Autoencoder Denoiser').launch()
