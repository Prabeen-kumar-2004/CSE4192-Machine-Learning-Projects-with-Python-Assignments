"""OCR transcription draft from the source-code appendix. NOT verified runnable.
Review and correct OCR substitutions/indentation before execution.
"""

# ===== PDF PAGE 17 =====
16
Listing 1: train.py — full training, evaluation and deployment pipeline.
2| Cats vs Dogs - Transfer Learning Pipeline
3| Deep Learning Laboratory - Lab Assignment 03
4| Reference implementation (TensorFlow / Keras)
5
6} import os, time, numpy as np, tensorflow as tf
7, from tensorflow.keras import layers, models, optimizers, callbacks, applications
8| from tensorflow.keras.preprocessing import image_dataset_from_directory
9) import matplotlib.pyplot as plt
10| from sklearn.metrics import (confusion_matrix, classification_report,
11 roc_curve, auc, precision_score, recall_score, f1_score)
12
14| # 1. Configuration
15. | Bown nnn ne
16, IMG_SIZE = (128, 128)
17| BATCH_SIZE = 32
18) SEED = 42
19| EPOCHS_FE = 10 # feature-extraction epochs
20| EPOCHS_FT = 10 # fine-tuning epochs
21| DATA_DIR- = "cats_and_dogs" # contains train/ and test/
22) AUTOTUNE = tf.dataAUTOTUNE
23
1-7-1 Ua tatalatatetatatatetatatatataetatatatatatanatelateratatetatetatatatetatanalenstenatatatatatatatatelatalstanatenatarelanaiatanatanasenarenananatate
25| # 2. Data loading (test set is held out, never used for tuning)
27| train_ds = image_dataset_from_directory(
28 os.path.join(DATA_DIR, "train"), labels="inferred", label_mode="binary",
29 image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED,
30 validation_split=0.2, subset="training")
31) val_ds = image_dataset_from_directory(
32 os.path.join(DATA_DIR, "train"), labels="inferred", label_mode="binary",
33 image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED,
34 validation_split=0.2, subset="validation")
35) test_ds = image_dataset_from_directory(
36 os.path.join(DATA_DIR, "test"), labels="inferred", label_mode="binary",
37 image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False)
39| class_names = train_ds.class_names
40) train_ds = train_ds.prefetch(AUTOTUNE)
41) val_ds = val_ds.prefetch(AUTOTUNE)
42) test_ds = test_ds.prefetch(AUTOTUNE)
43
44| # --------- 2-2-2 2-2 ono no no nnn nn nnn nn nn nnn nnn nnn nnn nn nnn nn enn n nn nn ee ene ee
45| # 3. Augmentation + per-model preprocessing
47| data_augmentation = models.Sequential([
48 layers.RandomFlip("horizontal"),
49 layers.RandomRotation(0.12),
50 layers.RandomZoom(0.15),
51 layers.RandomTranslation(0.1, 0.1),
52) J, name="augmentation")
53
54 BACKBONES = {
55 "VGG16": (applications. VGG16, applications.vgg16.preprocess_input),
56 "ResNet50O": (applications.ResNet5O, applications.resnet.preprocess_input),
57 "MobileNetV2": (applications.MobileNetV2, applications.mobilenet_v2.preprocess_input),
58 "EfficientNetBO": (applications.EfficientNetBO, applications.efficientnet.preprocess_input),
59 "Xception": (applications.Xception, applications.xception.preprocess_input),
60] }
61
62 | # ----------- 2-2-2 2-2 en nnn nnn nn nn nnn nnn nnn enn e
63| # 4. Model builder (frozen base + new head)
65| def build_model(name, dropout=0.3, dense_units=128):
66 net_fn, preprocess = BACKBONES[name]
67 base = net_fn(include_top=False, weights="imagenet",
68 input_shape=IMG_SIZE + (3,))
69 base.trainable = False
70 inp = layers.Input(shape=IMG_SIZE + (3,))
71 x = data_augmentation(inp)

# ===== PDF PAGE 18 =====
17
72 Xx = preprocess(x)
73 x = base(x, training=False)
74 x = layers.GlobalAveragePooling2D()(x)
75 x = layers.Dropout(dropout)(x)
76 x = layers.Dense(dense_units, activation="relu")(x)
77 x = layers.Dropout(dropout)(x)
78 out = layers.Dense(1, activation="sigmoid")(x)
79 model = models.Model(inp, out, name=name)
80 return model, base
81
82 | Horna nnn nnn nnn nnn nner
83| # 5. Two-stage training: feature extraction, then fine-tuning
57 alae alaaaalaalatlaatatelaetetalatatalateatelatetataiatelalaiaatalatelaieienalateieieieieiaenenenenenennaenennanaaa
85) def train_model(name, unfreeze_last=30, Ir_fe=1e-3, Ir_ft=1e-5):
86 model, base = build_model(name)
87 es = callbacks.EarlyStopping(monitor="val_loss", patience=4,
88 restore_best_weights=True)
89 model.compile(optimizer=optimizers.Adam(Ir_fe),
90 loss="binary_crossentropy", metrics=["accuracy"])
91 tO = time.time()
92 h1 = model.fit(train_ds, validation_data=val_ds,
93 epochs=EPOCHS FE, callbacks=[es], verbose=2)
94
95 # --- fine-tuning: unfreeze the deepest layers only ---
96 base.trainable = True
o7 for layer in base.layers[:-unfreeze_last]:
98 layer.trainable = False
99 model.compile(optimizer=optimizers.Adam(Ir_ft),
100 loss="binary_crossentropy", metrics=["accuracy"])
101 h2 = model.fit(train_ds, validation_data=val_ds,
102 epochs=EPOCHS FT, callbacks=[es], verbose=2)
103 train_time = time.time() - tO
104 return model, (h1, h2), train_time
105
106 | ff - n-nonane nnn nn nnn nnn nn nn nnn nnn nnn nnn nn nn nnn nnn nnn n nnn cee nnnne
107| # 6. Evaluation
108 | Hf mann nnn nnn nnn nnn nn nner
109) def evaluate(model):
110) y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel()
111 y_prob =~ model.predict(test_ds).ravel()
112 y_pred = (y_prob >= 0.5).astype(int)
113 fpr, tpr, _ = roc_curve(y_true, y_prob)
114 return {
115 "acc":  float((y_pred == y_true).mean()),
116 "prec": precision_score(y_true, y_pred),
117 "rec": recall_score(y_true, y_pred),
118) "f1": f1_score(y_true, y_pred),
119| "auc": auc(fpr, tpr),
120 "cm": — confusion_matrix(y_true, y_pred),
121 "report": classification_report(y_true, y_pred, target_names=class_names),
122 }
123
11-7 alata aatlatetatelatetataiatetalaietaieatelateiatelateiatetaaielaieiaielaneieieisnaiaieiaieialaieianeianeiaieieneianeieieiaieneinenaneienaiae
125} # 7. Run the controlled comparison over all five backbones
126 | Hf -n- no n nnn nnn nn nnn nn nn nnn nnn nn nnn nn nnn nn nnn nn nn nnn nnn nnn nner nnn renee
127, results = {}
128 for name in BACKBONES:
129) model, hist, t = train _model(name)
130 metrics = evaluate(model)
131 metrics["train_time"] = t
132 metrics["params"] = model.count_params()
133 results[name] = metrics
134 model.save(f"model_{name}.keras")
135] print(f"{name}: acc={metrics[ acc ]:.3f} auc={metrics[ auc ]:.3f} "
136| f'"'time={t:.0f}s | params={metrics[ params ]:,}")
137
TCT: ala aatlatelaelatatatatatataaieaielatelatatateiateiatetatatalaieiatelateiatelaiaiaieiaaialeieiaieianeiaieienelaieieieiaieeienenneieneiate
139| # 8. Deployment (Streamlit) - app.py
140 | Hf warn nnn nnn nnn nnn nn nn nnn nnn nn nn nnn nnn nnn nnn nn nn nnn nnn nn ncn errs eer nrnne
141) STREAMLIT_APP = r
142) import streamlit as st, numpy as np
143) import tensorflow as tf

# ===== PDF PAGE 19 =====
18
144 from PIL import Image
145
146 | st.set_page_config(page_title="Cat vs Dog Classifier", layout="centered")
147) st.title("Cat vs Dog Image Classifier")
148 | model = tf.keras.models.load_model("model_EfficientNetBO.keras")
149
150 | file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
151 | if file:
152 img = Image.open(file).convert("RGB")
153 st.image(img, caption="Uploaded image", use_column_width=True)
154 Xx = np.array(img.resize((128, 128)))[None, ...].astype("float32")
155 p = float(model.predict(x).ravel()[O])
156 label = "Dog" if p >= 0.5 else "Cat"
157 conf = pif p >= 0.5 else 1-p
158 st.subheader(f"Prediction: {label}")
159 st.write(f"Confidence: {conf*100:.2f}%")
160
161) with open("app.py", "w") as f:
162 f.write(STREAMLIT_APP)
163| # Launch with: streamlit run app.py
B Additional Results
Table 3: Per-class results for the best model (EfficientNetBO) on the test set.
Class Precision Recall F1 Support
Cat (0) 0.972 0.986 0.979 70
Dog (1) 0.986 0.971 0.978 70
C Deployment Screenshots
The deployed Streamlit application was run locally and tested on held-out images. Figures 12
and 13 show the running interface for a dog and a cat input: in each case the user uploads
an image, the app displays it, applies the same 128 x 128 preprocessing used in training, and
reports the predicted class with its confidence.
