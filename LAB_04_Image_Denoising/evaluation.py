import numpy as np
from skimage.metrics import structural_similarity

def evaluate_images(clean,pred,n_ssim=None):
    clean,pred=clean.reshape(-1,28,28),pred.reshape(-1,28,28)
    mse=np.mean((clean-pred)**2,axis=(1,2))
    n=len(clean) if n_ssim is None else min(n_ssim,len(clean))
    return {'MSE':float(mse.mean()),'MAE':float(np.abs(clean-pred).mean()),'PSNR':float(np.mean(10*np.log10(1/np.maximum(mse,1e-10)))),'SSIM':float(np.mean([structural_similarity(clean[i],pred[i],data_range=1.) for i in range(n)]))}
