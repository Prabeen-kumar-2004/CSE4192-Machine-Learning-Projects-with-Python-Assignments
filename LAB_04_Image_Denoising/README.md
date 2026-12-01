# LAB 04 — Image Denoising Using Autoencoders

Organized reconstruction of the notebook listing on PDF pages 20–28. The five architectures, shared training configuration, noise and latent sweeps, reconstruction metrics and basic Gradio demo follow the report. Notebook displays and plots have been simplified; the elaborate studio shown in the report screenshots is not reproduced. Model serialization and a separate command-line entry point were added. The demo chooses the highest measured SSIM rather than a hard-coded model. No original trained weights or reported numerical results are included.

## Run
Use a Python environment compatible with TensorFlow. Install dependencies with `pip install -r requirements.txt`. Run `python main.py` to train all five models and latent-dimension experiments. For a quick run use `python main.py --epochs 1 --skip-latent-sweep`. MNIST downloads automatically. Optional `--retrain-per-noise` enables matched-noise retraining. Run `python app.py` to launch Gradio after training. Generated models, CSVs and plots are stored in `artifacts/`.

The original experiment uses 25 epochs, batch size 256, Adam at 0.001, MSE and Gaussian noise factor 0.3. Results depend on actual training. Syntax checked only; full training and UI not verified.
