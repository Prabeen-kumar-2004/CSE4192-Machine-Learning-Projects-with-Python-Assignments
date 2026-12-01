# LAB 03 — Cats vs Dogs Image Classification

Transfer learning using VGG16, ResNet50, MobileNetV2, EfficientNetB0 and Xception. Source: LAB 03 report, Appendix A, PDF pages 17–19. The listing was transcribed and cleaned for Python syntax; the Streamlit app was separated from the embedded string and given a missing-model check. The listing does not implement all the report's additional EDA and tuning experiments. Original reported accuracy is not independently reproduced.

## Setup
Download the dataset from https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification and arrange it as follows (remove unreadable images first):

```
cats_and_dogs/
  train/cats/
  train/dogs/
  test/cats/
  test/dogs/
```

Run from this folder:

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Training downloads ImageNet weights and saves five `.keras` files. The app uses EfficientNetB0, the report's selected model. Dataset and trained weights are not included. Only syntax was checked, not full training or deployment.
