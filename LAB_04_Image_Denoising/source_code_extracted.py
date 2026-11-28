"""Raw PDF text extraction, NOT verified runnable Python.
PDF font/OCR extraction can corrupt identifiers, punctuation and indentation.
Use source_code_extracted.txt and the original PDF pages to verify before running.
"""


===== SOURCE PDF PAGE 21 =====

 
21 
 
 
11   varnings. filtervarnings(" ignore" ) 
12  os. makedirs(" figures" , exist_ok=True) 
13 
14  # 
COJFIGYR47IOJ 
1 Ğ SEED 
= 42 
16  N0ISE_FACT0R 
= 0. 3 
# noise tecet used to 7R4IJ the main modets 
1 Ž  N0ISE_LEVELS 
= [0. 1, 0. 2, 0. 3, 0. 4, 0. 5) # Step 3 / Step /O 
18  LATENT_DIMS 
= [8, 16, 32, 64, 128) 
# Step // 
 
19 DEFAULT_LATENT 
= 32 
20 EP0CHS 
= 25 
# main training #identicat for att / modets) 
21 
SWEEP_EP0CHS 
= 10 
# shorter training for the tatent / noise sueeps 
22 BATCH_SIZE 
= 256 
23 LEARNING_RATE 
= 1e-3 
24 VAL_FRACTI0N 
= 0. 1 
2Ğ N_SSIM_SWEEP 
= 2000 
# SSIU computed on this many test images in sueeps #speed) 
26 RETRAIN_PER_N0ISE = False 
# 7rue - atso retrain ecery modet for ecery noise tecet # 
stou) 
2Ž  # 
28 
29  keras. utils. set_random_seed( SEED) 
30  rng = np. random. default_rng( SEED) 
31 
32  print(" TensorFlov : ", tf. __version__) 
33  gpus = tf. config. list_physical_devices(" GPU") 
34  print(" GPU 
: ", gpus if gpus else " None ( running on CPU - enable a GPU in Runtime 3 Change runtime 
type) ") 
3Ğ 
36 
3Ž  ( x_train_rav, y_train_rav) , ( x_test_rav, y_test_rav) = keras. datasets. mnist. load_data() 
38 
39  print(" Train images : ", x_train_rav. shape, x_train_rav. dtype) 
40  print(" Train labels : ", y_train_rav. shape) 
41  print(" Test images  : ", x_test_rav. shape) 
42  print(" Test labels  : ", y_test_rav. shape) 
43  print(" Pixel range  : ", x_train_rav. min() , "-", x_train_rav. max())  
44 
4Ğ  # Representatice images 
46  fig, axes = plt. subplots( 2, 10, figsize=( 15, 3. 6))  
4Ž  for i, ax in enumerate( axes. ravel()) : 
48 
ax. imshov( x_train_rav[i) , cmap=" gray") ; ax. set_title( int( y_train_rav[i) )) ; ax. axis(" off") 
49  plt. suptitle(" Sample MNIST training images") ; plt. tight_layout() 
Ğ0  plt. savefig(" figures/01_sample_images. png" , dpi=150) ; plt. shov() 
Ğ1 
Ğ2 # Ctass distribution, piset histogram, mean digit 
Ğ3 fig, ax = plt. subplots( 1, 3, figsize=( 16, 3. 6)) 
Ğ4 counts = np. bincount( y_train_rav) 
ĞĞ  ax[0). bar( range( 10) , counts) ; ax[0). set_title(" Training class distribution") ; ax[0). set_xlabel(" digit") ; 
ax[0). set_ylabel(" count" ) 
Ğ6  ax[1). hist( x_train_rav[: 5000). ravel() , bins=50, log=True) ; ax[1). set_title(" Pixel intensity histogram ( log 
y) ") 
ĞŽ  ax[2). imshov( x_train_rav. mean( axis=0) , cmap=" gray") ; ax[2). set_title(" Mean training image") ; ax[2). axis(" 
off") 
Ğ8  plt. tight_layout() ; plt. savefig(" figures/02_eda. png" , dpi=150) ; plt. shov() 
Ğ9 
60  fig, axes = plt. subplots( 1, 10, figsize=( 15, 2))  
61  for d, ax in enumerate( axes) : 
62 
ax. imshov( x_train_rav[y_train_rav == d). mean( axis=0) , cmap=" gray") ; ax. set_title( f" mean ' (d)' ") ; ax. 
axis(" off") 
63  plt. tight_layout() ; plt. shov() 
64 
6Ğ 
66 # Step 2: ftoat32, normatise fO, 2//J -› fO, /J. Images kept as #J, 28, 28); reshaped per modet type tater. 
6Ž  x_full = x_train_rav. astype(" float32") / 255. 0 
68  x_test = x_test_rav. astype(" float32") / 255. 0 
69 
Ž0  # 7rain / catidation sptit #stratified) 
Ž1  idx_tr, idx_val = train_test_split( np. arange( len( x_full)) , test_size=VAL_FRACTI0N, 
Ž2 
stratify=y_train_rav, random_state=SEED) 
Ž3  x_train, x_val = x_full[idx_tr) , x_full[idx_val) 
Ž4  print(" Train: ", x_train. shape, " I Val: ", x_val. shape, " I Test: ", x_test. shape) 
ŽĞ 
Ž6 # Step 3: Gaussian noise s_noisy - ctip#s + nf v J#O, /), O, /) 
ŽŽ  def add_noise( x, nf, seed) : 


===== SOURCE PDF PAGE 22 =====

 
22 
 
 
 
Ž8 
Ž9 
80 
81 
82 
83 
84 
8Ğ 
86 
8Ž 
88 
89 
90 
91 
92 
93 
94 
9Ğ 
96 
9Ž 
98 
99 
100 
r = np. random. default_rng( seed) 
return np. clip( x + nf * r. normal( 0. 0, 1. 0, x. shape) , 0. 0, 1. 0) . astype(" float32") 
x_train_noisy = add_noise( x_train, N0ISE_FACT0R, seed=1) 
x_val_noisy 
= add_noise( x_val, 
N0ISE_FACT0R, seed=2) 
# Fised noisy 7ES7 sets for ecery noise tecet #same noise drau for ecery modet -› fair comparison) 
all_levels = sorted( set( N0ISE_LEVELS + [N0ISE_FACT0R) ))  
test_noisy = (nf: add_noise( x_test, nf, seed=1000 + int( round( nf * 100))) for nf in all_levels) 
x_test_noisy = test_noisy[N0ISE_FACT0R) 
# Originat cs noisy at ecery noise factor 
shov = rng. choice( len( x_test) , 10, replace=False) 
# same /O test images used for att figures 
fig, axes = plt. subplots( 1 + len( all_levels) , 10, figsize=( 15, 1. 55 * ( 1 + len( all_levels)))) 
for j , k in enumerate( shov) : 
axes[0, j ). imshov( x_test[k) , cmap=" gray") ; axes[0, j ). axis(" off") 
for r, nf in enumerate( all_levels, start=1) : 
axes[r, j ). imshov( test_noisy[nf) [k) , cmap=" gray") ; axes[r, j ). axis(" off") 
axes[0, 0). set_title(" 0riginal", loc=" left", fontsize=9) 
for r, nf in enumerate( all_levels, start=1) : 
axes[r, 0). set_title( f" noise factor (nf)", loc=" left", fontsize=9) 
plt. tight_layout() ;  plt. savefig(" figures/03_original_vs_noisy. png" ,  dpi=150) ;  plt. shov() 
101 
102 
103 
104 
10Ğ 
106 
10Ž 
108 
109 
110 
111  
112 
113 
114 
11 Ğ 
116 
11 Ž 
118 
 
119 
120 
121 
122 
123 
124 
12Ğ 
126 
12Ž 
128 
129 
130 
131 
132 
133 
134 
13Ğ 
136 
13Ž 
138 
139 
140 
141 
142 
143 
144 
14Ğ 
146 
14Ž 
148 
149 
 
# 
/. Yndercomptete 4E 
def build_undercomplete( latent=DEFAULT_LATENT) : 
inp = keras. Input((784, ) , name=" input") 
x = layers. Dense( 256, activation=" relu") ( inp) 
x = layers. Dense( 128, activation=" relu") ( x) 
z = layers. Dense( latent, activation=" relu", name=" latent") ( x) 
# tatent «« 78) 
x = layers. Dense( 128, activation=" relu") ( z) 
x = layers. Dense( 256, activation=" relu") ( x) 
out = layers. Dense( 784, activation=" sigmoid", name=" output") ( x) 
return keras. Model( inp, out, name=" Undercomplete_AE" ) 
# 
2. Sparse 4E 
def build_sparse( latent=128, l1=1e-4) : 
inp = keras. Input((784, ) , name=" input") 
x = layers. Dense( 256, activation=" relu") ( inp) 
z  =  layers. Dense( latent,  activation=" relu",  name=" latent", 
activity_regularizer=regularizers. l1( l1)) ( x) 
# sparsity penatty on 
actications 
x = layers. Dense( 256, activation=" relu") ( z) 
out = layers. Dense( 784, activation=" sigmoid", name=" output") ( x) 
return keras. Model( inp, out, name=" Sparse_AE") 
# 
3. Denoising 4E 
def build_denoising( latent=DEFAULT_LATENT) : 
inp = keras. Input((784, ) , name=" input") 
x = layers. Dropout( 0. 1) ( inp) 
# masking noise #training onty) 
x = layers. GaussianNoise( 0. 1) ( x) 
# estra Gaussian corruption #training onty) 
x = layers. Dense( 512, activation=" relu") ( x) 
x = layers. Dense( 256, activation=" relu") ( x) 
z = layers. Dense( latent, activation=" relu", name=" latent") ( x) 
x = layers. Dense( 256, activation=" relu") ( z) 
x = layers. Dense( 512, activation=" relu") ( x) 
out = layers. Dense( 784, activation=" sigmoid", name=" output") ( x) 
return keras. Model( inp, out, name=" Denoising_AE" ) 
# 
). Concotutionat 4E 
def build_conv( latent=None) : 
# tatent-Jone -› futty concotutionat code of shape 7s7s8 #-392 catues) 
# tatent-int  -› dense bottteneck #used onty for the tatent-dimension esperiment) 
inp = keras. Input((28, 28, 1) , name=" input") 
x = layers. Conv2D( 32, 3, activation=" relu", padding=" same") ( inp) 
x = layers. MaxPooling2D( 2, padding=" same") ( x) 
# /)s/) 
x = layers. Conv2D( 64, 3, activation=" relu", padding=" same") ( x) 
x = layers. MaxPooling2D( 2, padding=" same") ( x) 
# 7s7 
if latent is None: 
z = layers. Conv2D( 8, 3, activation=" relu", padding=" same", name=" latent") ( x) 
# 7s7s8 
x = z 
else: 
x = layers. Flatten() ( x) 


===== SOURCE PDF PAGE 23 =====

 
23 
 
 
 
1 Ğ0 
1 Ğ1 
1 Ğ2 
1 Ğ3 
1 Ğ4 
1 ĞĞ 
1 Ğ6 
1 ĞŽ 
1 Ğ8 
 
1 Ğ9 
160 
161 
162 
163 
164 
16Ğ 
166 
16Ž 
168 
169 
1 Ž0 
1 Ž1 
1 Ž2 
1 Ž3 
1 Ž4 
1 ŽĞ 
1 Ž6 
1 ŽŽ 
1 Ž8 
1 Ž9 
180 
181 
182 
183 
184 
18Ğ 
186 
18Ž 
188 
189 
190 
191 
192 
193 
194 
19Ğ 
196 
19Ž 
198 
199 
200 
201 
202 
203 
204 
20Ğ 
206 
20Ž 
208 
209 
210 
211  
 
212 
213 
214 
21 Ğ 
z = layers. Dense( latent, activation=" relu", name=" latent") ( x) 
x = layers. Dense( 7 * 7 * 64, activation=" relu") ( z) 
x = layers. Reshape((7, 7, 64)) ( x) 
x = layers. Conv2D( 64, 3, activation=" relu", padding=" same") ( x) 
x = layers. UpSampling2D( 2) ( x) 
# /)s/) 
x = layers. Conv2D( 32, 3, activation=" relu", padding=" same") ( x) 
x = layers. UpSampling2D( 2) ( x) 
# 28s28 
out = layers. Conv2D( 1, 3, activation=" sigmoid", padding=" same", name=" output") ( x) 
return keras. Model( inp, out, name=" Convolutional_AE" if latent is None else " Conv_AE_dense_bottleneck" 
) 
# 
/.  Contractice 4E 
class ContractiveDense( layers. Layer) : 
# Sigmoid Dense tayer that adds the contractice penatty tam v llJ_h#s)ll_F"2 to the toss. 
# For h - sigmoid#¥s+b): llJll_F"2 - sum_j #h_j #/-h_j))"2 v sum_i ¥_ij"2 
#ctosed form) 
def __init__( self, units, lam=1e-4, **kvargs) : 
super() . __init__(**kvargs) 
self. units, self. lam = units, lam 
def build( self, input_shape) : 
self. kernel = self. add_veight( name=" kernel",  shape=( input_shape[-1) ,  self. units) , 
initializer=" glorot_uniform" ,  trainable=True) 
self. bias = self. add_veight( name=" bias", shape=( self. units, ) , initializer=" zeros", trainable=True) 
def call( self, x) : 
h = tf. sigmoid( tf. matmul( x, self. kernel) + self. bias) 
dh = h * ( 1. 0 - h) 
v_sq = tf. reduce_sum( tf. square( self. kernel) , axis=0) 
# #units, ) 
penalty = tf. reduce_mean( tf. reduce_sum( tf. square( dh) * v_sq, axis=1)) 
self. add_loss( self. lam * penalty) 
return h 
def build_contractive( latent=DEFAULT_LATENT, lam=1e-4) : 
inp = keras. Input((784, ) , name=" input") 
x = layers. Dense( 256, activation=" relu") ( inp) 
z = ContractiveDense( latent, lam=lam, name=" latent") ( x) 
x = layers. Dense( 256, activation=" relu") ( z) 
out = layers. Dense( 784, activation=" sigmoid", name=" output") ( x) 
return keras. Model( inp, out, name=" Contractive_AE") 
# name -› #buitder, input kind, kuargs) 
M0DELS = ( 
" Undercomplete AE":  ( build_undercomplete, " flat", (" latent":  DEFAULT_LATENT)) , 
" Sparse AE": 
( build_sparse, 
" flat", (" latent": 128)) , 
" Denoising AE": 
( build_denoising, 
 " flat", (" latent": DEFAULT_LATENT)) , 
" Convolutional AE": ( build_conv, 
" img",    (" latent":  None)) , 
" Contractive AE": 
( build_contractive, 
" flat", (" latent": DEFAULT_LATENT)) , 
) 
def fmt( x, kind) : 
# #J, 28, 28) -› modet input shape 
return x. reshape( len( x) , 784) if kind == " flat" else x. reshape( len( x) , 28, 28, 1) 
# Buitd att modets, print summaries and trainabte parameters 
models = () 
for name, ( builder, kind, kv) in M0DELS. items() : 
keras. utils. set_random_seed( SEED) 
models[name) = builder(**kv) 
print("\n" + " =" * 90 + f"\n(name)\n" + " =" * 90) 
models[name) . summary() 
param_table = pd. DataFrame(( 
" Model": list( models) , 
" Trainable params": [int( np. sum([np. prod( v. shape) for v in m. trainable_veights) )) for m in models. 
values() ) , 
" Latent size": [" 32", " 128 ( overcomplete, L1-sparse) ", " 32", " 7x7x8 = 392", " 32 ( sigmoid) ") , 
)) 
display( param_table) 
216 
21 Ž 
218 
219 
220 
 
def train_model( model, kind, epochs=EP0CHS, x_tr_n=None, x_tr=None, x_v_n=None, x_v=None, verbose=0) : 
x_tr_n = x_train_noisy if x_tr_n is None else x_tr_n 
x_tr 
= x_train 
if x_tr 
is None else x_tr 
x_v_n = x_val_noisy 
if x_v_n is None else x_v_n 


===== SOURCE PDF PAGE 24 =====

 
24 
 
 
 
221 
222 
223 
224 
22Ğ 
226 
22Ž 
228 
229 
230 
231 
232 
233 
234 
 
23Ğ 
x_v 
= x_val 
if x_v 
is None else x_v 
model. compile( optimizer=keras. optimizers. Adam( LEARNING_RATE) , loss=" mse", metrics=[" mse", " mae") ) 
t0 = time. time() 
h = model. fit( fmt( x_tr_n, kind) , fmt( x_tr, kind) , 
# JOIS7 input -› CŁE4J target 
validation_data=( fmt( x_v_n, kind) , fmt( x_v, kind)) , 
epochs=epochs, batch_size=BATCH_SIZE, shuffle=True, verbose=verbose) 
return h. history, time. time() - t0 
histories, train_time = (), () 
for name, ( builder, kind, kv) in M0DELS. items() : 
print( f"\n333 Training (name)") 
hist, t = train_model( models[name) , kind, epochs=EP0CHS, verbose=2) 
histories[name) , train_time[name) = hist, t 
print( f" 
finished in (t:. 1f)s I final train loss (hist[' loss' ) [-1):. 5f) I final val loss (hist[' 
val_loss' ) [-1):. 5f)") 
236 
23Ž 
238 
239 
240 
 
241 
242 
243 
244 
24Ğ 
246 
24Ž 
248 
249 
2Ğ0 
2Ğ1 
2Ğ2 
2Ğ3 
 
fig, axes = plt. subplots( 2, 3, figsize=( 16, 8)) ; axes = axes. ravel() 
for ax, ( name, h) in zip( axes, histories. items()) : 
ax. plot( h[" loss") , label=" train loss") ; ax. plot( h[" val_loss") , label=" val loss") 
ax. set_title( name) ; ax. set_xlabel(" epoch") ; ax. set_ylabel(" loss ( MSE + reg. ) ") ; ax. grid( alpha=. 3) ; ax. 
legend() 
# comparison of pure reconstruction USE on catidation data 
for name, h in histories. items() : 
axes[5). plot( h[" val_mse") , label=name) 
axes[5). set_title(" Validation reconstruction MSE ( all models) ") ; axes[5). set_yscale(" log") 
axes[5). set_xlabel(" epoch") ; axes[5). grid( alpha=. 3) ; axes[5). legend( fontsize=8) 
plt. tight_layout() ; plt. savefig(" figures/04_loss_curves. png" , dpi=150) ; plt. shov() 
# simpte ocerfitting indicator 
for name, h in histories. items() : 
gap = h[" val_mse") [-1) - h[" mse") [-1) 
best = int( np. argmin( h[" val_mse") )) + 1 
print( f"(name: 18s) best val epoch: (best: 2d)/(EP0CHS) I final ( val-train) MSE gap: (gap: +. 5f)") 
2Ğ4 
2ĞĞ 
2Ğ6 
2ĞŽ 
2Ğ8 
2Ğ9 
260 
261 
262 
263 
264 
26Ğ 
266 
26Ž 
 
268 
269 
2Ž0 
2Ž1 
 
2Ž2 
2Ž3 
2Ž4 
2ŽĞ 
 
denoised = () 
# name -› #/OOOO, 28, 28) cteaned test images #main noise tecet) 
infer_time = () 
for name, ( builder, kind, kv) in M0DELS. items() : 
t0 = time. time() 
p = models[name). predict( fmt( x_test_noisy, kind) , batch_size=1024, verbose=0) 
infer_time[name) = time. time() - t0 
denoised[name) = p. reshape(-1, 28, 28) 
def shov_results( name, idx=shov) : 
n = len( idx) 
fig, axes = plt. subplots( 3, n, figsize=( 1. 5 * n, 4. 8)) 
for j , k in enumerate( idx) : 
for r, ( img, lab) in enumerate([( x_test[k) , " 0riginal") , ( x_test_noisy[k) , " Noisy") , ( denoised[ 
name) [k) , " Cleaned") ) ) : 
axes[r, j ). imshov( img, cmap=" gray", vmin=0, vmax=1) ; axes[r, j ). axis(" off") 
if j == 0: axes[r, j ). set_title( lab, loc=" left", fontsize=10) 
plt. suptitle( f"(name)  ( noise factor (N0ISE_FACT0R)) ", y=1. 02) 
plt. tight_layout() ; plt. savefig( f" figures/05_results_(name. replace(' ' , ' _') ). png" , dpi=150, 
bbox_inches=" tight" ) ; plt. shov() 
for name in M0DELS: 
shov_results( name) 
2Ž6 
2ŽŽ 
2Ž8 
2Ž9 
280 
281 
282 
283 
284 
28Ğ 
286 
28Ž 
288 
 
def evaluate_images( clean, pred, n_ssim=None) : 
# USE, U4E, PSJR #data_range - /) and SSIU #scikit-image) aceraged ocer images 
clean = clean. reshape(-1, 28, 28) ; pred = pred. reshape(-1, 28, 28) 
mse_i = np. mean((clean - pred) ** 2, axis=( 1, 2))  
mae_i  = np. mean( np. abs( clean - pred) , axis=( 1, 2))  
psnr_i = 10 * np. log10( 1. 0 / np. maximum( mse_i, 1e-10))  
n = len( clean) if n_ssim is None else min( n_ssim, len( clean))  
ssim_i = [ssim_fn( clean[i) , pred[i) , data_range=1. 0) for i in range( n) ) 
return (" MSE": float( mse_i. mean()) , " MAE": float( mae_i. mean()) , 
" PSNR": float( psnr_i. mean()) , " SSIM": float( np. mean( ssim_i)) ) 
rovs = [(" Model": " Noisy input ( no denoising) ", " Parameters": 0, " Train Time ( s) ": 0. 0, " Inference ( s/10k) 
": 0. 0, 


===== SOURCE PDF PAGE 25 =====

 
25 
 
 
 
289 
290 
291 
292 
 
293 
294 
29Ğ 
296 
29Ž 
298 
299 
300 
301 
302 
 
303 
304 
30Ğ 
306 
30Ž 
308 
309 
310 
 
311  
312 
313 
314 
**evaluate_images( x_test, x_test_noisy) )) 
for name in M0DELS: 
rovs. append((" Model":  name,  " Parameters":  models[name). count_params() , 
" Train Time ( s) ": round( train_time[name) , 1) , " Inference ( s/10k) ": round( infer_time[name 
) , 3) , 
**evaluate_images( x_test, denoised[name) ) )) 
results = pd. DataFrame( rovs) 
# Obsercations cotumn #auto-generated from the numbers) 
ae = results. iloc[1:). copy() 
ranks = (m: ae. sort_values( k, ascending=( k in [" MSE", " MAE") )) [" Model"). tolist() for m, k in 
[(" MSE", " MSE") , (" MAE", " MAE") , (" PSNR", " PSNR") , (" SSIM", " SSIM") ) ) 
obs = [" Reference: Gaussian noise added, no model applied") 
for name in ae[" Model"):  
notes = [f" rank (ranks[' SSIM' ). index( name) + 1)/5 SSIM", f" rank (ranks[' PSNR' ). index( name) + 1)/5 PSNR 
") 
if name == ae. sort_values(" Parameters") . iloc[-1) [" Model"):  notes. append(" most parameters") 
if name == ae. sort_values(" Parameters") . iloc[0) [" Model"):  notes. append(" fevest parameters") 
if name == ae. sort_values(" Train Time ( s) ") . iloc[-1) [" Model"): notes. append(" slovest to train") 
obs. append(" , ". j oin( notes))  
results[" 0bservations") = obs 
pd. set_option(" display. vidth",  250) ;  pd. set_option(" display. max_colvidth",  100) 
display( results. style. format((" MSE": "(:. 5f)", " MAE": "(:. 4f)", " PSNR": "(:. 2f)", " SSIM": "(:. 4f)", " 
Parameters": "(: , )")) 
. highlight_min( subset=[" MSE", " MAE") , color="#c8f7c5", axis=0) 
. highlight_max( subset=[" PSNR", " SSIM") , color="#c8f7c5", axis=0)) 
results. to_csv(" model_comparison. csv",  index=False) 
31 Ğ 
316 
31 Ž 
318 
319 
 
320 
321 
322 
323 
324 
 
32Ğ 
 
326 
32Ž 
328 
329 
330 
331 
332 
 
333 
 
334 
33Ğ 
 
fig, axes = plt. subplots( 2, 3, figsize=( 17, 8)) ; axes = axes. ravel() 
labels = [m. replace(" ", "\n", 1) for m in results[" Model"))  
colors = ["#999999") + ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974") 
for ax, metric, better in zip( axes[: 4) , [" MSE", " MAE", " PSNR", " SSIM") , [" lover", " lover", " higher" , " 
higher" ) ) : 
b = ax. bar( labels, results[metric) , color=colors) 
ax. bar_label( b, fmt="%. 4f" if metric ! = " PSNR" else "%. 2f", fontsize=8) 
ax. set_title( f"(metric) ((better) is better) ") ; ax. tick_params( axis=" x", labelsize=7) 
ae = results. iloc[1:)  
axes[4). bar( ae[" Model") ,  ae[" Parameters") ,  color=colors[1:) ) ;  axes[4). set_title(" Trainable parameters") ; 
axes[4). tick_params( axis=" x", rotation=30, labelsize=8) 
axes[5). bar( ae[" Model") , ae[" Train Time ( s) ") , color=colors[1:) ) ; axes[5) . set_title( f" Training time ( s) , ( 
EP0CHS) epochs") ; axes[5). tick_params( axis=" x", rotation=30, labelsize=8) 
plt. tight_layout() ;  plt. savefig(" figures/06_metric_comparison. png" ,  dpi=150) ;  plt. shov() 
# Quatity cs cost 
plt. figure( figsize=( 6. 5, 4. 5)) 
for _, r in ae. iterrovs() : 
plt. scatter( r[" Train Time ( s) ") , r[" PSNR") , s=max( r[" Parameters") / 1500, 30) , alpha=. 7) 
plt. annotate( r[" Model") , ( r[" Train Time ( s) ") , r[" PSNR") ) , fontsize=8, xytext=( 4, 4) , textcoords=" 
offset points") 
plt. xlabel(" Training time ( s) ") ; plt. ylabel(" PSNR ( dB) ") ; plt. title(" Quality vs computational cost ( bubble 
= #params) ") 
plt. grid( alpha=. 3) ; plt. tight_layout() ; plt. savefig(" figures/07_quality_vs_cost. png" , dpi=150) ; plt. shov() 
336 
33Ž 
338 
339 
340 
341 
342 
343 
344 
34Ğ 
346 
34Ž 
348 
349 
3Ğ0 
3Ğ1 
 
3Ğ2 
 
def get_encoder( model) : 
return keras. Model( model. input,  model. get_layer(" latent") . output) 
x_cl_sub, x_no_sub = x_test[: 2000) , x_test_noisy[: 2000) 
rovs, latents = [) , () 
for name, ( builder, kind, kv) in M0DELS. items() : 
enc = get_encoder( models[name) ) 
z_c = enc. predict( fmt( x_cl_sub, kind) , verbose=0) . reshape( len( x_cl_sub) , -1) 
z_n = enc. predict( fmt( x_no_sub, kind) , verbose=0) . reshape( len( x_no_sub) , -1) 
latents[name) = z_n 
rovs. append((" Model": name, " Latent size": z_n. shape[1) , 
" Fraction of *zero activations ('t1e-3) ": float( np. mean( np. abs( z_n) 't 1e-3)) , 
" Mean I activationI ": float( np. mean( np. abs( z_n))) , 
" Latent shift II z( noisy) -z( clean) II / II z( clean) II ": 
float( np. mean( np. linalg. norm( z_n - z_c, axis=1) / ( np. linalg. norm( z_c, axis=1) + 1e 
-8))) )) 
latent_stats = pd. DataFrame( rovs) 


===== SOURCE PDF PAGE 26 =====

 
26 
 
 
 
3Ğ3 
 
3Ğ4 
3ĞĞ 
3Ğ6 
3ĞŽ 
3Ğ8 
3Ğ9 
 
360 
 
361 
362 
display( latent_stats. style. format((latent_stats. columns[2): "(:. 3f)", latent_stats. columns[3): "(:. 3f)", 
latent_stats. columns[4): "(:. 3f)")))  
fig, axes = plt. subplots( 1, 2, figsize=( 12, 3. 6)) 
for name in [" Undercomplete AE", " Sparse AE"):  
axes[0). hist( latents[name). ravel() , bins=60, alpha=. 6, label=name, log=True) 
axes[0). set_title(" Latent activation histogram ( log y) ") ; axes[0). legend() 
axes[1). bar( latent_stats[" Model") , latent_stats. iloc[: , 4) , color=["#4C72B0", "#55A868", "#C44E52", "#8172 
B2", "#CCB974") ) 
axes[1). set_title(" Relative latent shift caused by noise ( lover = more robust) ") ; axes[1). tick_params( axis 
=" x", rotation=25, labelsize=8) 
plt. tight_layout() ;  plt. savefig(" figures/08_latent_analysis. png" ,  dpi=150) ;  plt. shov() 
363 
364 
36Ğ 
366 
36Ž 
368 
369 
3Ž0 
3Ž1 
3Ž2 
3Ž3 
3Ž4 
3ŽĞ 
3Ž6 
3ŽŽ 
 
3Ž8 
 
3Ž9 
 
380 
381 
 
382 
 
383 
 
384 
38Ğ 
 
noise_rovs = [) 
for nf in all_levels: 
base = evaluate_images( x_test, test_noisy[nf) , n_ssim=N_SSIM_SWEEP) 
noise_rovs. append((" Model": " Noisy input", " Noise": nf, **base)) 
for name, ( builder, kind, kv) in M0DELS. items() : 
p = models[name). predict( fmt( test_noisy[nf) , kind) , batch_size=1024, verbose=0) 
noise_rovs. append((" Model": name, " Noise": nf, **evaluate_images( x_test, p, n_ssim=N_SSIM_SWEEP) )) 
noise_df = pd. DataFrame( noise_rovs) 
def plot_noise( df, title, fname) : 
fig, axes = plt. subplots( 1, 4, figsize=( 20, 4))  
for ax, m in zip( axes, [" MSE", " MAE", " PSNR", " SSIM") ) : 
for name, g in df. groupby(" Model", sort=False) : 
ax. plot( g[" Noise") , g[m) , marker=" o", label=name, **((" color": " gray", " ls": "--") if name == 
" Noisy input" else ()))  
ax. set_xlabel(" noise factor") ; ax. set_ylabel( m) ; ax. set_title( f"(m) vs noise factor") ; ax. grid( 
alpha=. 3) 
axes[0). legend( fontsize=8) ; plt. suptitle( title) ; plt. tight_layout() ; plt. savefig( fname, dpi=150) ; plt. 
shov() 
plot_noise( noise_df, f" Models trained at noise (N0ISE_FACT0R), tested at different noise levels", " figures 
/09_noise_sveep. png" ) 
display( noise_df. pivot( index=" Model", columns=" Noise", values=" PSNR") . round( 2) . style. set_caption(" PSNR ( dB 
) by noise factor"))  
display( noise_df. pivot( index=" Model", columns=" Noise", values=" SSIM") . round( 4) . style. set_caption(" SSIM by 
noise factor"))  
noise_df. to_csv(" noise_sveep. csv",  index=False) 
386 
38Ž 
388 
389 
390 
391 
392 
 
393 
394 
39Ğ 
396 
39Ž 
398 
399 
400 
401 
 
# OP7IOJ4Ł #RE7R4IJ_ PER_JOISE - 7rue): retrain ecery modet at each noise tecet and test at the S4UE tecet 
if RETRAIN_PER_N0ISE: 
rovs = [) 
for nf in N0ISE_LEVELS: 
xtr_n, xv_n = add_noise( x_train, nf, seed=11) , add_noise( x_val, nf, seed=12) 
rovs. append((" Model": " Noisy input", " Noise": nf, **evaluate_images( x_test, test_noisy[nf) , n_ssim 
=N_SSIM_SWEEP) )) 
for name, ( builder, kind, kv) in M0DELS. items() : 
keras. backend. clear_session() ; keras. utils. set_random_seed( SEED) 
m = builder(**kv) 
train_model( m,  kind,  epochs=SWEEP_EP0CHS,  x_tr_n=xtr_n,  x_v_n=xv_n) 
p = m. predict( fmt( test_noisy[nf) , kind) , batch_size=1024, verbose=0) 
rovs. append((" Model": name, " Noise": nf, **evaluate_images( x_test, p, n_ssim=N_SSIM_SWEEP) )) 
print( f" noise (nf) I (name) done") 
noise_retrain_df = pd. DataFrame( rovs) 
plot_noise( noise_retrain_df, " Models retrained at each noise level ( matched train/test noise) ", " 
figures/10_noise_sveep_retrained. png" ) 
402  else: 
403 
print(" Skipped ( set RETRAIN_PER_N0ISE = True in the configuration cell to run this) . ") 
404 
40Ğ 
406 
40Ž 
408 
409 
410 
411  
412 
413 
414 
 
SWEEP_M0DELS = ( 
" Undercomplete AE": 
( build_undercomplete, " flat") , 
" Sparse AE": 
( build_sparse, 
" flat") , 
" Denoising AE": 
 ( build_denoising, 
 " flat") , 
" Convolutional AE ( dense z) ": 
( build_conv, 
" img") , 
" Contractive AE": 
 ( build_contractive, 
 " flat") , 
) 
lat_rovs = [) 
for name, ( builder, kind) in SWEEP_M0DELS. items() : 


===== SOURCE PDF PAGE 27 =====

 
27 
 
 
 
41 Ğ 
416 
41 Ž 
418 
419 
420 
421 
422 
 
423 
424 
42Ğ 
for d in LATENT_DIMS: 
keras. backend. clear_session() ; keras. utils. set_random_seed( SEED) 
m = builder( latent=d) 
_, t = train_model( m, kind, epochs=SWEEP_EP0CHS) 
p = m. predict( fmt( x_test_noisy, kind) , batch_size=1024, verbose=0) 
lat_rovs. append((" Model": name, " Latent": d, " Compression": 784 / d, " Params": m. count_params() , 
" Train Time ( s) ": t, **evaluate_images( x_test, p, n_ssim=N_SSIM_SWEEP) )) 
print( f"(name: 28s) latent=(d: 3d)  PSNR=(lat_rovs[-1) [' PSNR' ):. 2f)  SSIM=(lat_rovs[-1) [' SSIM' ): . 4f) 
params=(m. count_params() : , )") 
lat_df = pd. DataFrame( lat_rovs) 
lat_df. to_csv(" latent_sveep. csv", index=False) 
426 
42Ž 
428 
429 
430 
431 
432 
433 
434 
43Ğ 
436 
43Ž 
438 
439 
 
440 
441 
 
442 
443 
444 
 
44Ğ 
 
446 
 
fig, axes = plt. subplots( 1, 4, figsize=( 21, 4))  
for ax, m in zip( axes, [" MSE", " PSNR", " SSIM", " Params") ) : 
for name, g in lat_df. groupby(" Model", sort=False) : 
ax. plot( g[" Latent") , g[m) , marker=" o", label=name) 
ax. set_xscale(" log",  base=2) ;  ax. set_xticks( LATENT_DIMS) ;  ax. set_xticklabels( LATENT_DIMS) 
ax. set_xlabel(" latent dimension") ; ax. set_title( f"(m) vs latent dimension") ; ax. grid( alpha=. 3) 
axes[3). set_yscale(" log") ; axes[0). legend( fontsize=8) 
plt. tight_layout() ;  plt. savefig(" figures/11_latent_sveep. png",  dpi=150) ;  plt. shov() 
fig, ax = plt. subplots( figsize=( 7, 4. 5))  
for name, g in lat_df. groupby(" Model", sort=False) : 
ax. plot( g[" Params") , g[" PSNR") , marker=" o", label=name) 
for _, r in g. iterrovs() : ax. annotate( int( r[" Latent") ) , ( r[" Params") , r[" PSNR") ) , fontsize=7, xytext 
=( 3, 3) , textcoords=" offset points") 
ax. set_xscale(" log") ;  ax. set_xlabel(" parameters") ;  ax. set_ylabel(" PSNR ( dB) ") 
ax. set_title(" Reconstruction quality vs model complexity ( labels = latent dim) ") ; ax. grid( alpha=. 3) ; ax. 
legend( fontsize=8) 
plt. tight_layout() ;  plt. savefig(" figures/12_quality_vs_complexity. png" ,  dpi=150) ;  plt. shov() 
display( lat_df. pivot( index=" Model",  columns=" Latent",  values=" PSNR") . round( 2) . style. set_caption(" PSNR ( dB) 
by latent dimension"))  
display( lat_df. pivot( index=" Model", columns=" Latent", values=" SSIM") . round( 4) . style. set_caption(" SSIM by 
latent dimension"))  
44Ž 
448 
449 
4Ğ0 
4Ğ1 
4Ğ2 
4Ğ3 
 
4Ğ4 
4ĞĞ 
4Ğ6 
4ĞŽ 
4Ğ8 
4Ğ9 
460 
461 
 
462 
463 
464 
46Ğ 
466 
46Ž 
468 
469 
4Ž0 
 
4Ž1 
 
4Ž2 
4Ž3 
4Ž4 
4ŽĞ 
4Ž6 
4ŽŽ 
 
ae = results. iloc[1:). reset_index( drop=True) 
noisy_rov = results. iloc[0) 
best = lambda m, hi: ae. loc[ae[m). idxmax() if hi else ae[m). idxmin() , " Model") 
print(" === EVIDENCE-BASED SUMMARY ( noise factor = %. 1f) ===\n" % N0ISE_FACT0R) 
print( f" Noisy input baseline : MSE (noisy_rov. MSE:. 4f) I PSNR (noisy_rov. PSNR:. 2f) dB I SSIM (noisy_rov. 
SSIM:. 3f)") 
for m, hi in [(" MSE", False) , (" MAE", False) , (" PSNR", True) , (" SSIM", True) ): 
r = ae. loc[ae[m). idxmax() if hi else ae[m). idxmin() ) 
print( f" Best (m: 4s): (r. Model: 18s) ((r[m):. 4f)) ") 
gain = ae[" PSNR") - noisy_rov. PSNR 
print("\nPSNR improvement over the noisy input ( dB) : ") 
for n, g in zip( ae[" Model") , gain) : print( f" 
(n: 18s) (g: +. 2f)") 
big, slov, small = ae. loc[ae[" Parameters"). idxmax() ) , ae. loc[ae[" Train Time ( s) ") . idxmax() ) , ae. loc[ae[" 
Parameters") . idxmin() ) 
print( f"\nMost parameters 
: (big. Model) ((int( big. Parameters) : , )) ") 
print( f" Longest training time: (slov. Model) ((slov[' Train Time ( s) ' ):. 1f)s)  't- Q9 evidence") 
print( f" Fevest parameters 
: (small. Model) ((int( small. Parameters) : , )) ") 
# noise trend 
print("\nEffect of noise factor on the best model ( PSNR / SSIM / MSE) : ") 
bm = best(" PSNR", True) 
g = noise_df[noise_df. Model == bm). sort_values(" Noise") 
for _, r in g. iterrovs() : print( f" 
noise (r. Noise:. 1f): MSE (r. MSE:. 5f) I PSNR (r. PSNR:. 2f) I SSIM (r. 
SSIM:. 4f)") 
print( f" 
-3 from noise (g. Noise. min() ) to (g. Noise. max() ): PSNR (g. PSNR. iloc[-1) -g. PSNR. iloc[0): +. 2f) dB 
, SSIM (g. SSIM. iloc[-1) -g. SSIM. iloc[0): +. 3f), MSE x(g. MSE. iloc[-1) /g. MSE. iloc[0):. 1f)") 
# tatent trend 
print("\nEffect of latent dimension ( PSNR at smallest -3 largest latent) : ") 
for name, g in lat_df. groupby(" Model", sort=False) : 
g = g. sort_values(" Latent") 
print( f" 
(name: 28s) (g. PSNR. iloc[0):. 2f) -3 (g. PSNR. iloc[-1):. 2f) dB  ( params (int( g. Params. iloc[0) ) 
: , ) -3 (int( g. Params. iloc[-1) ) : , )) ") 


===== SOURCE PDF PAGE 28 =====

 
28 
 
 
 
4Ž8 
4Ž9 
480 
481 
482 
483 
484 
48Ğ 
486 
48Ž 
488 
489 
490 
491 
492 
493 
494 
49Ğ 
496 
49Ž 
498 
499 
Ğ00 
Ğ01 
Ğ02 
Ğ03 
Ğ04 
Ğ0Ğ 
Ğ06 
Ğ0Ž 
Ğ08 
Ğ09 
Ğ10 
Ğ11  
 
Ğ12 
Ğ13 
Ğ14 
Ğ1 Ğ 
 
B Deployment Screenshots 
The following screenshots show the deployed MNIST Autoencoder Denoising Studio ap-
plication running live. 
print("\nSparsity / robustness of latent codes: ") 
 
#
 
 
shutil. make_archive(" lab04_results", " zip", ". ", " figures" ) 
try: 
 
files. dovnload(" lab04_results. zip") ;
files. dovnload(" model_comparison. csv") 
files. dovnload(" noise_sveep. csv") ;  files. dovnload(" latent_sveep. csv") 
 
print(" Zip created: lab04_results. zip  (", e, ") ") 
! pip -q install gradio 
 
 
# change to any key of
 
app_model,  app_kind =
models[best_name) ,  M0DELS[best_name) [1) 
 
im = Image. fromarray( np. array( img) . astype(" uint8")) . convert(" L") . resize((28,
28)) 
x = np. array( im, dtype=" float32") [None) / 255. 0 
# #/, 28, 28) 
 
#
 
 
up = lambda a: np. kron( a. reshape( 28, 28) , np. ones((8, 8))) 
# upscate for disptay 
 
 
 
noise first") , 
gr. Slider( 0. 0, 0. 6, value=0. 3, label=" Noise factor") ) , 
outputs=[gr. Image( label=" Noisy input") , gr. Image( label=" Denoised output") ) , 
title=" MNIST Autoencoder Denoiser") 
 
