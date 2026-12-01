import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow import keras
from autoencoders import BUILDERS
from data_preprocessing import load_data, add_noise, fmt
from evaluation import evaluate_images

LEVELS=[.1,.2,.3,.4,.5]
DIMS=[8,16,32,64,128]

def train(model,name,train,val,epochs,factor=.3):
    model.compile(optimizer=keras.optimizers.Adam(1e-3),loss='mse',metrics=['mse','mae'])
    t=time.perf_counter()
    h=model.fit(fmt(add_noise(train,factor,1),name),fmt(train,name),validation_data=(fmt(add_noise(val,factor,2),name),fmt(val,name)),epochs=epochs,batch_size=256,verbose=2)
    return h.history,time.perf_counter()-t

def predict(model,x,name):
    return model.predict(fmt(x,name),batch_size=1024,verbose=0).reshape(-1,28,28)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--sweep-epochs',type=int,default=10)
    p.add_argument('--skip-latent-sweep',action='store_true')
    p.add_argument('--retrain-per-noise',action='store_true')
    a=p.parse_args()
    out=Path('artifacts'); out.mkdir(exist_ok=True)
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    keras.utils.set_random_seed(42)
    tr,va,te,y=load_data()
    noisy={n:add_noise(te,n,1000+int(round(n*100))) for n in LEVELS}
    baseline=noisy[.3]
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    ax[0].bar(range(10),np.bincount(y)); ax[0].set_title('Class distribution')
    ax[1].hist(tr[:5000].ravel(),bins=50,log=True); ax[1].set_title('Pixel intensity')
    ax[2].imshow(tr.mean(axis=0),cmap='gray'); ax[2].set_title('Mean image')
    fig.tight_layout(); fig.savefig(figures/'eda.png'); plt.close(fig)
    rows=[{'Model':'Noisy input','Parameters':0,**evaluate_images(te,baseline)}]
    noise_rows=[{'Model':'Noisy input','Noise':n,**evaluate_images(te,x,2000)} for n,x in noisy.items()]
    latent_rows=[]
    for name,builder in BUILDERS.items():
        keras.utils.set_random_seed(42)
        model=builder(); h,t=train(model,name,tr,va,a.epochs)
        start=time.perf_counter(); pred=predict(model,baseline,name); elapsed=time.perf_counter()-start
        rows.append({'Model':name,'Parameters':model.count_params(),'Train Time (s)':t,'Inference (s)':elapsed,**evaluate_images(te,pred)})
        model.save(out/f'{name}.keras')
        pd.DataFrame(h).to_csv(out/f'{name}_history.csv',index=False)
        fig,ax=plt.subplots(); ax.plot(h['loss'],label='train'); ax.plot(h['val_loss'],label='validation'); ax.legend(); fig.savefig(figures/f'{name}_loss.png'); plt.close(fig)
        fig,axes=plt.subplots(3,10,figsize=(15,5))
        for r,images in enumerate([te,baseline,pred]):
            for j in range(10): axes[r,j].imshow(images[j],cmap='gray',vmin=0,vmax=1); axes[r,j].axis('off')
        fig.savefig(figures/f'{name}_reconstruction.png'); plt.close(fig)
        enc=keras.Model(model.input,model.get_layer('latent').output)
        zc=enc.predict(fmt(te[:2000],name),verbose=0).reshape(2000,-1)
        zn=enc.predict(fmt(baseline[:2000],name),verbose=0).reshape(2000,-1)
        latent_rows.append({'Model':name,'Latent size':zn.shape[1],'Fraction near zero':np.mean(np.abs(zn)<1e-3),'Mean absolute activation':np.abs(zn).mean(),'Relative latent shift':np.mean(np.linalg.norm(zn-zc,axis=1)/(np.linalg.norm(zc,axis=1)+1e-8))})
        for n,x in noisy.items(): noise_rows.append({'Model':name,'Noise':n,**evaluate_images(te,predict(model,x,name),2000)})
    results=pd.DataFrame(rows); results.to_csv(out/'model_comparison.csv',index=False)
    pd.DataFrame(latent_rows).to_csv(out/'latent_analysis.csv',index=False)
    pd.DataFrame(noise_rows).to_csv(out/'noise_sweep.csv',index=False)
    best=results.iloc[1:].sort_values('SSIM',ascending=False).iloc[0]['Model']
    (out/'best_model.txt').write_text(best)
    print(results.to_string(index=False)); print('Best by SSIM:',best)
    if not a.skip_latent_sweep:
        sweep=[]
        for name,builder in BUILDERS.items():
            for d in DIMS:
                keras.backend.clear_session(); keras.utils.set_random_seed(42)
                model=builder(latent=d); _,t=train(model,name,tr,va,a.sweep_epochs)
                sweep.append({'Model':name,'Latent':d,'Compression':784/d,'Params':model.count_params(),'Train Time (s)':t,**evaluate_images(te,predict(model,baseline,name),2000)})
        pd.DataFrame(sweep).to_csv(out/'latent_sweep.csv',index=False)
    if a.retrain_per_noise:
        sweep=[]
        for n,x in noisy.items():
            for name,builder in BUILDERS.items():
                keras.backend.clear_session(); keras.utils.set_random_seed(42)
                model=builder(); train(model,name,tr,va,a.sweep_epochs,n)
                sweep.append({'Model':name,'Noise':n,**evaluate_images(te,predict(model,x,name),2000)})
        pd.DataFrame(sweep).to_csv(out/'noise_retrained.csv',index=False)

if __name__=='__main__': main()
