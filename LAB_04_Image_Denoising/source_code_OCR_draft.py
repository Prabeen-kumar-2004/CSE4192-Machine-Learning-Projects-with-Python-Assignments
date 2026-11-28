"""OCR transcription draft from the source-code appendix. NOT verified runnable.
Review and correct OCR substitutions/indentation before execution.
"""

# ===== PDF PAGE 21 =====
1 varnings. filtervarnings(” ignore” )

12. os. makedirs(” figures”, exist_ok=True)

13

14. #f-------------------------. COJFIGYR47IO§ ------------------------

1G SEED = 42

16 NOISE FACTOR = 0.3 # noise tecet used to 7R4IJ the main modets

1Z NOISE _LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5) # Step 3 / Step /O

18 LATENT DIMS = [8, 16, 32, 64, 128) # Step //

19 DEPAUL _LALENL = 82

20 EPOCHS = 25 # main training #identicat for att / modets)

21 SWEEP_EPOCHS = 10 # shorter training for the tatent / noise sueeps

22 BATCH _SIZE = 256

23 LEARNING RATE = le-3

24 WAL FRACTION =01

26 N_SSIM SWEEP = 2000 # SSIU computed on this many test images in sueeps #speed)

26 RETRAIN PER_NOISE = False # 7rue - atso retrain ecery modet for ecery noise tecet #
stou)

22 #------------------------------------------------------------------

28

29 keras. utils. set_random_seed (SEED)

30 rng = np. random. default_rng (SEED)

31

32 print(”TensorFlov :”, tf. _version_)

33 gpus = tf. config. list_physical_devices(” GPU”)

34 print (” GPU :”, gpus if gpus else “None (running on CPU - enable a GPU in Runtime 3 Change runtime
type) ”)

36

36

3Z (x_train_rav, y_train_rav), (x_test_rav, y_test_rav) = keras. datasets. mnist. load_data()

38

39 print(’Train images :”, x_train_rav. shape, x_train_rav. dtype)

40. print(’Train labels :”, y_train_rav. shape)

41 print(’Test images :”, x_test_rav. shape)

42 print(“Test labels :”, y_test_rav. shape)

43 print(’Pixel range :”, x_train_rav. min), “”-”, x_train_rav. max ())

44

46 # Representatice images

46 fig, axes = plt. subplots(2, 10, figsize=(15, 3. 6))

42 for i, ax in enumerate(axes. ravel()) :

48 ax. imshov(x_train_rav[i) , cmap=" gray”) ; ax. set_title(int(y_train_rav[i) )) ; ax. axis(” off”)

49 plt. suptitle(”Sample MNIST training images”); plt. tight_layout ()

Go plt. savefig(” figures/01_sample_images. png”, dpi=150) ; plt. shov()

61

62 # Ctass distribution, piset histogram, mean digit

G3 fig, ax = plt. subplots(1, 3, figsize=(16, 3. 6))

G4 counts = np. bincount (y_train_rav)

66 ax[0). bar(range(10), counts); ax[0). set_title(’Training class distribution”) ; ax[0). set_xlabel(" digit”) ;
ax[0). set_ylabel (” count” )

66 ax[1). hist (x_train_rav[: 5000). ravel(), bins=50,  log=True) ; ax[1). set_title(”Pixel intensity histogram (log
y)”)

6Z ax[2). imshov(x_train_rav. mean(axis=0), cmap="gray”) ; ax[2). set_title(”Mean training image”) ; ax([2). axis(”
off”)

cs plt. tight_layout(); plt. savefig(” figures/02_eda. png”, dpi=150); plt. shov()

69

60 fig, axes = plt. subplots(1, 10, figsize=(15, 2))

61 for d, ax in enumerate(axes) :

62 ax. imshov(x_train_rav[y_train_rav == d). mean(axis=0), cmap="gray”) ; ax. set_title(f”mean * (d)’”); ax.
axis (" off”)

63 plt. tight_layout(); plt. shov()

64

6G

66 # Step 2: ftoat32, normatise fO,2//J -> fO,/J. Images kept as #J,28,28); reshaped per modet type tater.

ez x_full = x_train_rav. astype(”float32”) / 255. 0

68 x_test = x_test_rav. astype(”float32”) / 255. 0

69

zo # Train / catidation sptit #stratified)

zi idx_tr, idx_val = train_test_split (np. arange(len(x_full)), test_size=VAL_FRACTION,

22 stratify=y_train_rav, random_state=SEED)

z3 x_train, x_val = x_full[idx_tr), x_full[idx_val)

za print(’Train:”, x_train. shape, “I Val:”, x_val. shape, “I Test: ”, x_test. shape)

26

ze # Step 3: Gaussian noise s_noisy - ctip#s + nf v J#O,/), O, /)

zz def add_noise(x, nf, seed) :

21

# ===== PDF PAGE 22 =====
28 r = np. random. default_rng (seed)
z9 return np. clip(x + nf * r. normal(0. 0, 1.0, x. shape), 0.0, 1. 0). astype(” float32”)
80
81 x_train_noisy = add_noise(x_train, NOISE FACTOR, seed=1)
82 x_val_noisy = add_noise(x_val, NOISE_FACTOR, seed=2)
83
84 # Fised noisy 7ES7 sets for ecery noise tecet #same noise drau for ecery modet -> fair comparison)
86 all_levels = sorted(set(NOISE_LEVELS + [NOISE FACTOR) ))
86 test_noisy = (nf: add_noise(x_test, nf, seed=1000 + int(round(nf * 100))) for nf in all_levels)
8Z x_test_noisy = test_noisy[NOISE_FACTOR)
88
89 # Originat cs noisy at ecery noise factor
90 shov = rng. choice(len(x_test), 10, replace=False) # same /O test images used for att figures
91 fig, axes = plt. subplots(1 + len(all_levels), 10, figsize=(15, 1.55 * (1 + len(all_levels))))
92 for j, k in enumerate(shov) :
93 axes[0, j). imshov(x_test[k) , cmap="gray”); axes[0, j). axis(“off”)
94 for r, nf in enumerate(all_levels, start=l) :
96 axes[r, j). imshov(test_noisy[nf) [k) , cmap="gray”); axes[r, j). axis(’ off”)
96 axes[0, 0). set_title(’ Original”, loc="left”, fontsize=9)
92 for r, nf in enumerate(all_levels, start=1):
98 axes[r, 0). set_title(f’ noise factor (nf)”, loc="left”, fontsize=9)
99 plt. tight_layout(); plt. savefig(” figures/03_original_vs_noisy. png”, dpi=150); plt. shov(
100
101
102. #------------------------------ /. Yndercomptete 4 ------------------------------
103. def build_undercomplete(latent=DEFAULT_ LATENT) :
104 inp = keras. Input ((784, ) , name=” input”)
106 x = layers. Dense(256, activation="relu”) (inp)
106 x = layers. Dense(128, activation="relu”) (x)
102 z = layers. Dense(latent, activation="relu”, name=" latent”) (x) # tatent «« 78)
108 x = layers. Dense(128, activation="relu”) (z)
109 x = layers. Dense(256, activation="relu”) (x)
110 out = layers. Dense(784, activation="sigmoid”, name=" output”) (x)
111 return keras. Model(inp, out, name=”" Undercomplete_AE” )
112
BREE | (33 ocooosescsocsosccsossssssasoss 2, Gigs GIS scocsesossessssss]ss998S2S999252909259
114. def build_sparse(latent=128, 1l=le-4):
116 inp = keras. Input ((784, ), name=" input”)
116 x = layers. Dense(256, activation="relu”) (inp)
1Z z = layers. Dense( latent, activation=” relu’, name=" latent”,
118 activity_regularizer=regularizers. 11(11)) (x) # sparsity penatty on
actications
119 x = layers. Dense(256, activation="relu”) (z)
120 out = layers. Dense(784, activation="sigmoid”, name=" output”) (x)
121 return keras. Model(inp, out, mame=” Sparse AE”)
122
PP | 33000000000800805050080202009089 €} athe) 41S 220938389083809938680898899950959
124 def build _denoising(latent=DEFAULT_LATENT) :
126 inp = keras. Input ((784, ), name=" input”)
126 x = layers. Dropout (0. 1) (inp) # masking noise #training onty)
122 x = layers. GaussianNoise(0. 1) (x) # estra Gaussian corruption #training onty)
128 x = layers. Dense(512, activation="relu”) (x)
129 x = layers. Dense(256, activation="relu”) (x)
130 z = layers. Dense(latent, activation="relu”, name=” latent”) (x)
131 x = layers. Dense(256, activation="relu”) (z)
132 x = layers. Dense(512, activation="relu”) (x)
133 out = layers. Dense(784, activation="sigmoid”, name=" output”) (x)
134 return keras. Model(inp, out, name=”"Denoising AE” )
136
136 | $f ~~ >> mmm m === === +) Concotutionat 4E -------- 7-7 n rrr rrr
182 def build_conv(latent=None) :
138 # tatent-Jone -> futty concotutionat code of shape 7s7s8 #-392 catues)
_ # tatent-int -> dense bottteneck #used onty for the tatent-dimension esperiment)
140 inp = keras. Input ((28, 28, 1), name=” input”)
141 x = layers. Conv2D(32, 3, activation="relu”, padding=” same”) (inp)
142 x = layers. MaxPooling2D(2, padding=”" same”) (x) # /)s/)
143 x = layers. Conv2D(64, 3, activation="relu”, padding=” same”) (x)
144 x = layers. MaxPooling2D(2, padding=”" same”) (x) # 7s7
146 if latent is None:
146 z = layers. Conv2D(8, 3, activation="relu”, padding="same”, name=”" latent”) (x) # 75758
142 REG
_ else:
149 x = layers. Flatten() (x)
22

# ===== PDF PAGE 23 =====
160 z = layers. Dense(latent, activation="relu”, name=” latent”) (x)
161 x = layers. Dense(7 * 7 * 64, activation="relu”) (z)
162 x = layers. Reshape((7, 7, 64)) (x)
163 x = layers. Conv2D(64, 3, activation="relu”, padding=”" same”) (x)
164 x = layers. UpSampling2D(2) (x) # /)s/)
166 x = layers. Conv2D(32, 3, activation="relu”, padding=” same”) (x)
166 x = layers. UpSampling2D(2) (x) # 28528
162 out = layers. Conv2D(1, 3, activation="sigmoid”, padding=”same”, name=” output”) (x)
168 return keras. Model(inp, out, name="Convolutional_AE” if latent is None else ”Conv_AE_dense bottleneck”
)
169
160 | # ------------------------------ /. Contractice 4 --------------------------—-----------
461 class ContractiveDense(layers. Layer) :
162 # Sigmoid Dense tayer that adds the contractice penatty tam v IlJ_h#s)II_F"2 to the toss.
163 # For h - sigmoid#¥s+b): IIJIIF"2 - sum_j #h_j #/-h_j))"2 v sum_i ¥_ij"2 | #ctosed form)
164 def init__(self, units, lam=le-4, **kvargs) :
166 super(). __init__(**kvargs)
166 self. units, self. lam = units, lam
162
168 def build(self, input_shape) :
169 self. kernel = self. add_veight(name=”"kernel”, shape=(input_shape[-1) , self. units) ,
120 initializer=” glorot_uniform’, — trainable=True)
121 self. bias = self. add_veight(name="bias”, shape=(self. units, ), initializer="zeros”, trainable=True)
122
123 def call(self, x):
124 h = tf. sigmoid(tf. matmul(x, self. kernel) + self. bias)
126 dh = h * (1. 0 ~ h)
126 v_sq = tf. reduce_sum(tf. square(self. kernel), axis=0) # #units,)
1 penalty = tf. reduce_mean(tf. reduce_sum(tf. square(dh) * v_sq, axis=1))
128 self. add_loss(self. lam * penalty)
129 return h
180
181 def build_contractive (latent=DEFAULT_LATENT, lam=le-4) :
182 inp = keras. Input ((784, ), name=” input”)
183 x = layers. Dense(256, activation="relu”) (inp)
184 z = ContractiveDense(latent, lam=lam, name=” latent”) (x)
186 x = layers. Dense(256, activation="relu”) (z)
186 out = layers. Dense(784, activation="sigmoid”, name=" output”) (x)
182 return keras. Model(inp, out, name=”"Contractive_AE”)
188
189 # name -> #buitder, input kind, kuargs)
190 MODELS = (
191 “Undercomplete AE”: (build_undercomplete, “flat”, (“latent”: DEFAULT_LATENT)) ,
192 ”“Sparse AE”: (build_sparse, “flat”, (latent”: 128)),
193 “Denoising AE”: (build_denoising, “flat”, (“latent”: DEFAULT _LATENT)) ,
194 ”Convolutional AE”: (build_conv, ” img”, ( latent”: None)) ,
196 ”Contractive AE”: (build_contractive, ”flat”, (“latent”: DEFAULT_LATENT)) ,
196
192 ;
198 def fmt(x, kind) : # #J,28,28) -> modet input shape
199 return x. reshape(len(x), 784) if kind == “flat” else x. reshape(len(x), 28, 28, 1)
200
201 # Buitd att modets, print summaries and trainabte parameters
202 models = ()
203 for name, (builder, kind, kv) in MODELS. items() :
204 keras. utils. set_random_seed (SEED)
206 models[name) = builder (kv)
206 print(”\n” + “=” * 90 + £”\n(name)\n” + “=” * 90)
202 models[name) . summary ()
208
209 param_table = pd. DataFrame((
210 “Model”: list (models) ,
a “Trainable params”: [int(np. sum([np. prod(v. shape) for v in m. trainable_veights) )) for m in models.
values() ) ,
212 “Latent size”: [”32”, “128 (overcomplete, Ll-sparse)”, “32”, ”7x7x8 = 392”, “32 (sigmoid) ”),
213)
ata display (param_table)
216
216
21z def train_model(model, kind, epochs=EPOCHS, x_tr_n=None, x_tr=None, x_v_n=None, x_v=None, verbose=0) :
218 x_tr_n = x_train_noisy if x_tr_n is None else x_tr_n
219 x_tr = x_train if x_tr is None else x_tr
220 x_v_n = x_val_noisy if x_v_n is None else x vn
23

# ===== PDF PAGE 24 =====
221 XV = x_val if xv is None else x_v

222 model. compile(optimizer=keras. optimizers. Adam(LEARNING RATE) , loss="mse”, metrics=[“mse”, ~mae”) )

223 tO = time. time()

224 h = model. fit(fmt(x_tr_n, kind), fmt(x_tr, kind), # JOIS7 input -> CLE4J target

226 validation_data=(fmt(x_v_n, kind), fmt(x_v,  kind)) ,

226 epochs=epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=verbose)

22% return h. history, time. time() - tO

228

229 histories, train_time = (), Q

230 for name, (builder, kind, kv) in MODELS. items() :

231 print (f”\n333 Training (name)”)

232 hist, t = train_model(models[name) , kind, epochs=EPOCHS, verbose=2)

233 histories[name) , train_time[name) = hist, t

234 print (f” finished in (t:. 1f)s I final train loss (hist[’ loss’ ) [-1):. 5f) I final val loss (hist[’
val_loss’ ) [-1):. 5f)”)

236

236

23z fig, axes = plt. subplots(2, 3, figsize=(16, 8)); axes = axes. ravel()

238 for ax, (name, h) in zip(axes, histories. items()) :

239 ax. plot(h[” loss”), label=”train loss”); ax. plot(h[”val_loss”) , label="val loss”)

240 ax. set_title(name) ; ax. set_xlabel(” epoch”) ; ax. set_ylabel(” loss (MSE + reg. )”); ax. grid(alpha=. 3); ax.
legend ()

241 # comparison of pure reconstruction USE on catidation data

242 for name, h in histories. items() :

243 axes[5). plot(h[” val_mse”) ,  label=name)

244 axes[5). set_title(” Validation reconstruction MSE (all models)”) ; axes[5). set_yscale(” log”)

246 axes[5). set_xlabel(” epoch”) ; axes[5). grid(alpha=. 3) ; axes[5). legend(fontsize=8)

246 plt. tight_layout(); plt. savefig(” figures/04_loss curves. png”, dpi=150) ;  plt. shov()

2az

248 # simpte ocerfitting indicator

249 for name, h in histories. items() :

260 gap = h[”val_mse”) [-1) - h[’ mse”) [-1)

261 best = int (np. argmin(h[” val_mse”))) + 1

262 print(f” (name: 18s) best val epoch: (best: 2d)/(EPOCHS) I final (val-train) MSE gap: (gap: +. 5f)”)

263

264

266 denoised = () # name -> #/O000, 28,28) cteaned test images #main noise tecet)

266 infer_time = (0

262 for name, (builder, kind, kv) in MODELS. items() :

268 tO = time. time()

269 p = models[name). predict (fmt(x_test_noisy, kind), batch_size=1024, verbose=0)

260 infer_time[name) = time. time() - tO

261 denoised[name) = p. reshape(-1, 28, 28)

262

263 def shov_results(name, idx=shov) :

264 n = len(idx)

266 fig, axes = plt. subplots(3, n, figsize=(1.5 * n, 4. 8))

266 for j, k in enumerate (idx) :

262 for r, (img, lab) in enumerate([(x_test[k), “Original”), (x_test_noisy[k), “Noisy”), (denoised[
name) [k) , “Cleaned”)) ):

268 axes[r, j). imshov(img, cmap="gray”, vmin=0, vmax=l); axes[r, j). axis(’off”)

269 if j == 0: axes[r, j). set_title(lab, loc="left”, fontsize=10)

220 plt. suptitle(f” (name) (noise factor (NOISE_FACTOR))”, y=l. 02)

221 plt. tight_layout() ; plt. savefig(f” figures/05_results (name. replace? ”, 7 _’)). png”, dpi=150,
bbox_inches=” tight”) ; plt. shov()

222

223 for name in MODELS:

224 shov_results (name)

226

226

2zz def evaluate_images(clean, pred, n_ssim=None) :

228 # USE, U4E, PSIR #data_range - /) and SSIU #scikit-image) aceraged ocer images

229 clean = clean. reshape(-l, 28, 28); pred = pred. reshape(-l, 28, 28)

280 mse_i = np. mean((clean — pred) ** 2, axis=(1, 2))

281 mae_i = np. mean(np. abs(clean - pred), axis=(1, 2))

282 psnr_i = 10 * np. logl0(1. 0 / np. maximum(mse_i, 1le-10))

283 n = len(clean) if n_ssim is None else min(n_ssim, len(clean))

284 ssim_i = [ssim_fn(clean[i), pred[i), data_range=l. 0) for i in range(n) )

286 return (“MSE”: float(mse_i. mean()), “MAE”: float(mae_i. mean()) ,

286 “PSNR”: float(psnr_i. mean()), “SSIM’: float (np. mean(ssim_i)) )

282

288 rovs = [(“Model”: “Noisy input (no denoising)”, “Parameters”: 0, “Train Time (s)”: 0.0, “Inference (s/10k)
“: 0. 0,

24

# ===== PDF PAGE 25 =====
289 *kevaluate_images(x_test, x_test_noisy) ))

290 for name in MODELS:

291 rovs. append((” Model”: name, “Parameters”: models[name). count_params() ,

292 “Train Time (s)”: round(train_time[name), 1), “Inference (s/10k)”: round(infer_time[name
), 3),

293 *kevaluate_images(x_test, denoised[name) ) ))

204 results = pd. DataFrame(rovs)

296

296 # Obsercations cotumn #auto-generated from the numbers)

29Z ae = results. iloc[1:). copy

298 ranks = (m: ae. sort_values(k, ascending=(k in [”MSE”, “MAE”) )) [”Model”). tolistQ for mk in

299 [(’MSE”, “MSE”), (“MAE”, ”MAE”), (“PSNR’, ”PSNR”), (“SSIM’, ”SSIM”)) )

300 obs = [“Reference: Gaussian noise added, no model applied”)

301 for name in ae[” Model”):

302 notes = [frank (ranks[’ SSIM ). index(name) + 1)/5 SSIM’, f”rank (ranks[’ PSNR’ ). index(name) + 1)/5 PSNR
”)

303 if name == ae. sort_values(” Parameters”) . iloc[-1) [” Model”): notes. append(” most parameters”)

304 if name == ae. sort_values(” Parameters”) . iloc[0) [” Model”): notes. append(” fevest parameters”)

306 if name == ae. sort_values(“Train Time (s)”). iloc[-1) [”Model”): notes. append(”slovest to train”)

306 obs. append(”, ”. join(notes))

302 results[” Observations”) = obs

308

309 pd. set_option(” display. vidth”, 250) ; pd. set_option(” display. max_colvidth”, 100)

310  display(results. style. format ((’MSE”: ”(:. 5f)”, “MAE”: ”(:. 4£)”, “PSNR”: ”(:. 2f)”, “SSIM’: ”(:. 4f)”, ”
Parameters”: “(:, )”))

311 . highlight_min(subset=["MSE”, “MAE”),  color="#c8f7c5”, axis=0)

312 . highlight_max(subset=[” PSNR”, “SSIM’) , color="#c8f£7c5”, axis=0))

313 results. to_csv(” model_comparison. csv”,  index=False)

314

316

316 fig, axes = plt. subplots(2, 3, figsize=(17, 8)); axes = axes. ravel()

31Z labels = [m replace(” ”, “\n’, 1) for m in results[”Model”))

318 colors = [”#999999”) + [”#4C72B0”, “#554868”, “#C44E52”, “#8172B2”, ”#CCB974”)

319 for ax, metric, better in zip(axes[: 4), [”MSE”, “MAE”, “PSNR”, “SSIM”), ["lover”, “lover”, “higher”, ”
higher”) ) :

320 b = ax. bar(labels, results[metric) , color=colors)

321 ax. bar_label(b, fmt="%. 4f” if metric != “PSNR” else “%. 2f”, fontsize=8)

322 ax. set_title(f”’ (metric) ((better) is better) ”); ax. tick_params(axis="x”, labelsize=7)

323 ae = results. iloc[1:)

324 axes[4). bar(ae[” Model”) , ae[” Parameters”) , color=colors[1:) ); axes[4). set_title(” Trainable parameters”) ;
axes[4). tick_params(axis="x”, rotation=30, labelsize=8)

326 axes[5). bar(ae[” Model”), ael{”Train Time (s)”), color=colors[1:) ); axes[5). set_title(f’Training time (s), (
EPOCHS) epochs”) ;  axes[5). tick_params(axis="x”, rotation=30, labelsize=8)

326 plt. tight_layout();  plt. savefig(” figures/06_metric_comparison. png”,  dpi=150); plt. shov(

322

328 # Quatity cs cost

329 plt. figure(figsize=(6. 5, 4. 5))

330 for _, r in ae. iterrovs():

331 plt. scatter(r[”Train Time (s)”), r{”PSNR”), s=max(r[”Parameters”) / 1500, 30), alpha=. 7)

332 plt. annotate(r[”Model”), (r[”Train Time (s)”), r[”PSNR”)), fontsize=8, xytext=(4, 4), textcoords=”
offset points”)

333 plt. xlabel(”Training time (s)”); plt. ylabel(”PSNR (dB)”); plt. title(“Quality vs computational cost (bubble
= #params) ”)

334 plt. grid(alpha=. 3); plt. tight_layout() ;  plt. savefig(” figures/07_quality_vs_cost. png”, dpi=150); plt. shov()

336

336

33Z def get_encoder(model) :

338 return keras. Model(model. input, model. get_layer(” latent”) . output)

339

340 x_cl_sub, x_no_sub = x_test[: 2000) , x_test_noisy[: 2000)

341 rovs, latents=[), ()

342 for name, (builder, kind, kv) in MODELS. items() :

343 enc = get_encoder(models[name) )

344 zc = enc. predict( fmt( x_cl_sub, kind) , verbose=0) . reshape( len( x_cl_sub) , ~-1)

346 zn =enc. predict ( fmt( x_no_sub, kind) , verbose=0) . reshape( len( x_no_sub) , ~-1)

346 latents[name) = z_n

34Z rovs. append(("Model”: name, “Latent size”: z_n. shape[1) ,

348 ” Fraction of *zero activations ( tle-3) ”: float( np. mean( np. abs(z_n) ’t le-3)) ,

349 ”Mean I activation] ”: float(np. mean(np. abs(z_n))) ,

360 “Latent shift II z(noisy)-z(clean) II / II z(clean) II”:

361 float (np. mean(np. linalg. norm(z_n - z_c, axis=l) / (np. linalg. norm(z_c, axis=l) + le
~8)))))

362 latent_stats = pd. DataFrame (rovs)

25

# ===== PDF PAGE 26 =====
363 display(latent_stats. style. format ((latent_stats. columns[2): “(:. 3f)”,  latent_stats. columns[3): ”(:. 3f)”,
latent_stats. columns[4): “(:. 3f)”)))

364

366 fig, axes = plt. subplots(1, 2, figsize=(12, 3. 6))

366 for name in [”Undercomplete AE”, “Sparse AE”):

362 axes[0). hist(latents[name). ravel(), bins=60, alpha=. 6, label=name, log=True)

368 axes[0). set_title(”Latent activation histogram (log y)”); axes[0). legend()

369 axes[1). bar(latent_stats[” Model”) , latent_stats. iloc[:, 4), color=["#4C72B0”, “#55A868”", “#C44E52”, “#8172
B2”, “#CCB974”) )

360 axes[1). set_title(”Relative latent shift caused by noise (lover = more robust)”) ; axes[1l). tick_params (axis
="x", rotation=25, labelsize=8)

361 plt. tight_layout() ;  plt. savefig(” figures/08 latent_analysis. png”, dpi=150) ;  plt. shov()

362

363

364 noise_rovs = [)

366 for nf in all_levels:

366 base = evaluate_images(x_test, test_noisy[nf) , n_ssim=N_SSIM SWEEP)

362 noise_rovs. append((“Model”: “Noisy input”, “Noise”: nf, **base))

368 for name, (builder, kind, kv) in MODELS. items() :

369 p = models[name). predict(fmt(test_noisy[nf) , kind), batch_size=1024, verbose=0)

3Z0 noise_rovs. append((“Model”: name, “Noise”: nf, **evaluate_images(x_test, p, m_ssim=N_SSIM SWEEP) ))

321 noise_df = pd. DataFrame (noise_rovs)

322

323 def plot_noise(df, title, fname) :

324 fig, axes = plt. subplots(1, 4, figsize=(20, 4))

326 for ax, min zip(axes, [’MSE”, “MAE”, “PSNR”, “SSIM”)):

326 for name, g in df. groupby(” Model”, sort=False) :

32Z ax. plot(g[”Noise”), glm), marker="0", label=name, #**((“color”: “gray”, “ls”: ”--”) if name ==
”Noisy input” else ()))

328 ax. set_xlabel (“noise factor”) ; ax. set_ylabel(m) ; ax. set_title(f”(m) vs noise factor”); ax. grid(
alpha=. 3)

329 axes[0). legend(fontsize=8) ; plt. suptitle(title) ; plt. tight_layout(); plt. savefig(fname, dpi=150);  plt.
shov()

380

381 plot_noise(noise_df, f”Models trained at noise (NOISE_FACTOR), tested at different noise levels”, ” figures
/09_noise_sveep. png” )

382 display (noise_df. pivot (index=” Model”, columns="Noise”, values=” PSNR”) . round(2). style. set_caption(” PSNR (dB
) by noise factor”))

383 display (noise_df. pivot (index=” Model”, columns="Noise”, values=” SSIM”) . round(4) . style. set_caption(”SSIM by
noise factor”))

384 noise_df. to_csv(" noise_sveep. csv”,  index=False)

386

386

38z  # OP7IOJT4t #RE7R4IJ_PER_JOISE - 7rue): retrain ecery modet at each noise tecet and test at the S4UE tecet

388 if RETRAIN PER_NOISE:

389 rovs = [)

390 for nf in NOISE LEVELS:

391 xtr_n, xv_n = add_noise(x_train, nf, seed=11), add_noise(x_val, nf, seed=12)

392 rovs. append(("Model”: “Noisy input”, “Noise”: nf, **evaluate_images(x_test, test_noisy[nf), n_ssim
=N_SSIM_SWEEP) ))

393 for name, (builder, kind, kv) in MODELS. items() :

394 keras. backend. clear_session() ; keras. utils. set_random_seed(SEED)

306 m = builder (kv)

396 train_model (m, kind, epochs=SWEEP_EPOCHS, x_tr_n=xtr_n, X_v_n=xv_n)

302 p = m. predict (fmt(test_noisy[nf) , kind), batch_size=1024, verbose=0)

398 rovs. append((“Model”: name, “Noise”: nf, **evaluate_images(x_test, p, n_ssim=N_SSIM SWEEP) ))

399 print(f” noise (nf) I (name) done”)

400 noise_retrain_df = pd. DataFrame (rovs)

401 plot_noise(noise_retrain_df, “Models retrained at each noise level (matched train/test noise)”, ”
figures/10_noise_sveep_retrained. png” )

402 else:

403 print(’Skipped (set RETRAIN PER_NOISE = True in the configuration cell to run this). ”)

404

406

406 SWEEP_MODELS = (

40Z “Undercomplete AE”: (build_undercomplete, ” flat”) ,

408 ”“Sparse AE”: (build_sparse, “flat”),

409 “Denoising AE”: (build_denoising, “flat”),

410 ”Convolutional AE (dense z) ”: (build_conv, “img”),

4 ”Contractive AE”: (build_contractive, “flat”),

412)

413° lat_rovs = [)

414 for name, (builder, kind) in SWEEP_MODELS. items() :

26

# ===== PDF PAGE 27 =====
416 for d in LATENT _DIMS:

416 keras. backend. clear_session() ; keras. utils. set_random_seed (SEED)

az m = builder (latent=d)

418 _, t = train_model(m, kind, epochs=SWEEP_EPOCHS)

419 p = m predict (fmt(x_test_noisy, kind), batch_size=1024, verbose=0)

420 lat_rovs. append((“Model”: name, “Latent”: d, “Compression”: 784 / d, “Params”: m. count_params() ,

421 “Train Time (s)”: t, ‘**evaluate_images(x_test, p, n_ssim=N_SSIM SWEEP) ))

422 print(f” (name: 28s) latent=(d: 3d)  PSNR=(lat_rovs[-1) [’ PSNR’ ):. 2f) SSIM=(lat_rovs[-1) [ SSIM ): . 4f)

params=(m. count_params() :, )”)

423 lat_df = pd. DataFrame(lat_rovs)

424 lat_df. to_csv(” latent_sveep. csv”, _ index=False)

426

426

42z fig, axes = plt. subplots(1, 4, figsize=(21, 4))

428 for ax, min zip(axes, [’MSE”, “PSNR”, “SSIM’, “Params”) ):

429 for name, g in lat_df. groupby(”Model”, sort=False) :

430 ax. plot(g[”Latent”), glm), marker="0", label=name)

431 ax. set_xscale(” log”, base=2) ; ax. set_xticks(LATENT_DIMS) ; ax. set_xticklabels(LATENT_DIMS)

432 ax. set_xlabel(” latent dimension”) ; ax. set_title(f”(m) vs latent dimension”) ; ax. grid(alpha=. 3)

433 axes[3). set_yscale(” log”) ; axes[0). legend (fontsize=8)

434 plt. tight_layout(); plt. savefig(” figures/11_latent_sveep. png”, dpi=150) ; plt. shov()

436

436 fig, ax = plt. subplots(figsize=(7, 4. 5))

43z for name, g in lat_df. groupby(’Model”, sort=False) :

438 ax. plot(g[”Params”) , g[”PSNR”), marker="0", label=name)

439 for _, r in g. iterrovs(): ax. annotate(int(r[”Latent”)), (r[”Params”), r[”PSNR”)), fontsize=7, xytext
=(3, 3), textcoords=" offset points”)

440 ax. set_xscale(” log”) ; ax. set_xlabel(” parameters”) ; ax. set_ylabel(” PSNR (dB) ”)

441 ax. set_title(“Reconstruction quality vs model complexity (labels = latent dim)”); ax. grid(alpha=. 3); ax.
legend ( fontsize=8)

442 plt. tight_layout() ;  plt. savefig(” figures/12_quality_vs_ complexity. png”, dpi=150);  plt. shov()

443

444 display(lat_df. pivot (index=” Model”, columns=”" Latent”, values=” PSNR”) . round(2) . style. set_caption(” PSNR (dB)
by latent dimension”) )

446 display(lat_df. pivot (index=” Model”, columns=”Latent”, values=”SSIM”) . round(4). style. set_caption(” SSIM by
latent dimension”))

446

4az

448 ae = results. iloc[1:). reset_index (drop=True)

449 noisy_rov = results. iloc[0)

460 best = lambda m, hi: ae. loc[ae[m). idxmax() if hi else aelm). idxmin(), “ Model”)

461

462 print (“=== EVIDENCE-BASED SUMMARY (noise factor = %. 1f) ===\n” % NOISE_FACTOR)

463 print(f”Noisy input baseline : MSE (noisy_rov. MSE:. 4f) I PSNR (noisy_rov. PSNR:. 2f) dB I SSIM (noisy_rov.
SSIM:. 3f)”)

464 for m, hi in [(’MSE”, False), (’MAE”, False), (“PSNR”, True), (“SSIM’, True) ):

466 r = ae. loc[ae[m). idxmax() if hi else ae[m). idxmin() )

466 print(f”Best (m: 4s): (r. Model: 18s) ((r[m):. 4f)) ”)

46Z gain = ae[” PSNR”) — noisy_rov. PSNR

468 print(”\nPSNR improvement over the noisy input (dB) : ”)

469 for n, g in zip(ael”Model”), gain): print (f” (n: 18s) (g: +. 2f)”)

460

461 big, slov, small = ae. loc[ae[” Parameters”). idxmax()), ae. locfae[”Train Time (s)”). idxmax()), ae. loc[ae[”
Parameters”) . idxmin() )

462 print(f”\nMost parameters : (big. Model) ((int (big. Parameters) :, )) ”)

463 print(f”Longest training time: (slov. Model) ((slov[’ Train Time (s)’):. lf)s)  ’t- Q9 evidence”)

464 print(f”Fevest parameters : (small. Model) ((int(small. Parameters) : , )) ”)

466

466 # noise trend

46Z  print(”\nEffect of noise factor on the best model (PSNR / SSIM / MSE) : ”)

468 bm = best(” PSNR”, True)

469 g = noise_df[noise_df. Model == bm). sort_values(” Noise”)

420 for _, r in g. iterrovs(): print(f” noise (r. Noise:. lf): MSE (r. MSE:. 5f) I PSNR (r. PSNR:. 2f) I SSIM (r.
SSIM:. 4f)”)

421 print (£” -3 from noise (g. Noise. min()) to (g. Noise. max()): PSNR (g. PSNR. iloc[-1) ~g. PSNR. iloc[0): +. 2f) ¢B
, SSIM (g. SSIM. iloc[-1) -g. SSIM. iloc[0): +. 3f), MSE x(g. MSE. iloc[-1) /g. MSE. iloc[0):. 1f)”)

4z2

423 # tatent trend

424 print ("\nEffect of latent dimension (PSNR at smallest -3 largest latent) : ”)

426 for name, g in lat_df. groupby(”" Model”, sort=False) :

4z6 g = g. sort_values(” Latent”)

AZZ print (f” (name: 28s) (g. PSNR. iloc[0):. 2f) -3 (g. PSNR. iloc[-1):. 2f) dB (params (int(g. Params. iloc[0) )
:,) -3 (int (g. Params. iloc[-1)):,))”)

27

# ===== PDF PAGE 28 =====
428
4z9 print(”\nSparsity / robustness of latent codes: ”)
4so. display (latent_stats)
481
482
483 # Sace/dountoad att resutts #uorks in Cotab; etseuhere it just zips the fites)
484 import shutil
486 shutil. make_archive(” lab04_results”, “zip”, ”.”, ” figures”)
486 try:
48Z from google. colab import files
488 files. dovnload(” lab04_ results. zip”) ; files. dovnload(” model_comparison. csv”)
489 files. dovnload(” noise_sveep. csv”) ; files. dovnload(” latent_sveep. csv”)
490 except Exception as e:
491 print(”Zip created: lab04_results. zip (”, e ”)”)
492
493
494 !pip -q install gradio
496 import gradio as gr
496
49z best_name = “Convolutional AE” # change to any key of ‘modets’
498 app_model, app_kind = models[best_name) , MODELS[best_name) [1)
499
Goo def denoise_app(img, add_gaussian, nf) :
G01 from PIL import Image
Go2 im = Image. fromarray(np. array(img) . astype(“ uint8”)) . convert (“L”). resize((28, 28))
603 x = np. array(im, dtype="float32”) [None) / 255. 0 # #/,28,28)
G04 if x. mean() 30.5: x=1.0- x # UJIS7 - uhite digit on btack
G06 noisy = add_noise(x, nf, seed=int(time. timeQ)) if add_gaussian else x
G06 clean = app_model. predict (fmt (noisy, app_kind), verbose=0). reshape (28, 28)
Goz up = lambda a: np. kron(a. reshape(28, 28), np. ones((8, 8))) # upscate for disptay
G08 return up(noisy), up(clean)
fe)
Gio demo = gr. Interface (fn=denoise_app,
ern inputs=[gr. Image(label="Upload / drav a digit”), gr. Checkbox(True, label=”Add Gaussian
noise first”),
G12 gr. Slider(0. 0, 0. 6, value=0. 3, label="Noise factor”) ),
G13 outputs=[gr. Image(label="Noisy input”), gr. Image(label="Denoised output”) ) ,
614 title="MNIST Autoencoder Denoiser”)
6iG demo. launch (share=True)
B Deployment Screenshots
The following screenshots show the deployed MNIST Autoencoder Denoising Studio ap-
plication running live.
28
