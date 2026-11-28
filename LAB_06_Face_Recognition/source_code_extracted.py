"""Raw PDF text extraction, NOT verified runnable Python.
PDF font/OCR extraction can corrupt identifiers, punctuation and indentation.
Use source_code_extracted.txt and the original PDF pages to verify before running.
"""


===== SOURCE PDF PAGE 14 =====

14 
 
 
50  import tensorflov as tf 
51  from tensorflov. keras import layers, models 
52 
5Û  # ---------- paíhs ,I consíanís ---------- 
54  BASE_DIR 
= os. path. dirname( os. path. abspath( __file__))  
55  DATASET_DIR  = os. path. j oin( BASE_DIR, " dataset", " att_faces") 
5Ò  REG_DIR 
= os. path. j oin( BASE_DIR, " registered_users") 
5Ž  MODEL_PATH 
= os. path. j oin( BASE_DIR, " models", " siamese_nn. h5") 
58  WEIGHTS_PATH = os. path. j oin( BASE_DIR, " models", " shared_cnn. veights. h5") 
59  THRESH_PATH  = os. path. j oin( BASE_DIR, " models", " threshold. j son") 
Ò0  DB_PATH 
= os. path. j oin( BASE_DIR, " registered_users", " users. db") 
Ò1  IMG_H, IMG_W = 112, 92 
Ò2  INPUT_SHAPE = ( IMG_H, IMG_W, 1) 
ÒÛ 
Ò4 
Ò5  # ---------- preprocessing ---------- 
ÒÒ  def preprocess_face( gray) : 
ÒŽ 
“““uiní8 grayscate image (any size) -ž ftoaí32 array (112, 92, 1) in f0, 1]. “““ 
Ò8 
gray = cv2. resize( gray, ( IMG_W, IMG_H))  
Ò9 
gray = cv2. equalizeHist( gray) 
# reduces tighíing differences (uebcam vs daíaseí) 
Ž0 
return ( gray. astype(" float32") / 255. 0) . reshape( IMG_H, IMG_W, 1) 
Ž1 
Ž2  img_to_array = preprocess_face 
# name suggesíed in íhe assignmení 
ŽÛ 
Ž4  def load_img( path) : 
Ž5 
“““Read an image from disk as grayscate uiní8. “““ 
ŽÒ 
return cv2. imread( path, cv2. IMREAD_GRAYSCALE) 
ŽŽ 
Ž8  def get_data( dataset_dir=DATASET_DIR, num_train_ids=32) : 
Ž9 
“““Load AY9Y faces. Firsí ’num_ írain_ids’ peopte -ž írain, resí -ž íesí (sptií by ideníiíy). 
80 
Reíurns z_írain, y_írain, z_íesí, y_íesí, peopte_ names. “““ 
81 
num = lambda s: int("". j oin( c for c in s if c. isdigit()) or 0) 
82 
people = sorted([d for d in os. listdir( dataset_dir) 
8Û 
if os. path. isdir( os. path. j oin( dataset_dir, d)) ) , key=num) 
84 
X, y = [) , [) 
85 
for label, p in enumerate( people) : 
8Ò 
folder = os. path. j oin( dataset_dir, p) 
8Ž 
for f in sorted( os. listdir( folder)) : 
88 
if f. lover() . endsvith((". pgm", ". png" , ". j pg", ". j peg")) : 
89 
img = load_img( os. path. j oin( folder, f))  
90 
if img is not None: 
91 
X. append( preprocess_face( img)) ;  y. append( label) 
92 
X, y = np. array( X, dtype=" float32") , np. array( y) 
9Û 
tr = y í num_train_ids 
94 
return X[tr) , y[tr) , X[*tr) , y[*tr) , people 
95 
9Ò 
9Ž 
98 
99 
100 
101 
102 
10Û 
104 
105 
10Ò 
10Ž 
108 
109 
110 
111  
112 
11 Û 
114 
115 
11 Ò 
11 Ž 
118 
 
# ---------- pair generaíion ---------- 
def create_pairs( x, y, pairs_per_image=5, seed=0, return_ids=False) : 
“““Batanced posiíive (tabet 1) and negaíive (tabet 0) pairs, shuffted. 
For every image: ’pairs_ per_ image’ posiíives (same person) + íhe same number of negaíives. “““ 
rng = random. Random( seed) 
classes = np. unique( y) 
idx = (c: np. vhere( y == c) [0) for c in classes) 
pairs, labels, ids = [) , [) , [) 
for c in classes: 
for i in idx[c):  
for _ in range( pairs_per_image) : 
j = rng. choice([k for k in idx[c) if k ! = i) ) 
#  posiíive 
pairs. append([x[i) , x[j )) ) ; labels. append( 1. 0) ; ids. append(( y[i) , y[j ) ) ) 
c2 = rng. choice([k for k in classes if k ! = c) ) 
 # negaíive 
j = rng. choice( idx[c2) ) 
pairs. append([x[i) , x[j )) ) ; labels. append( 0. 0) ; ids. append(( y[i) , y[j ) ) ) 
order = list( range( len( pairs))) ; rng. shuffle( order) 
pairs = np. array( pairs, dtype=" float32") [order) 
labels = np. array( labels, dtype=" float32") [order) 
ids 
= np. array( ids) [order) 
return ( pairs, labels, ids) if return_ids else ( pairs, labels) 
119 
120  # ---------- visuatisaíion ---------- 
121  def shov_samples( x, y, n=10, title=" Pre-processed images") : 
122 
plt. figure( figsize=( 1. 6 * n, 2. 2))  


===== SOURCE PDF PAGE 15 =====

15 
 
 
 
12Û 
124 
125 
12Ò 
12Ž 
128 
129 
1 Û0 
1 Û1 
1 Û2 
1 ÛÛ 
1 Û4 
1 Û5 
1 ÛÒ 
1 ÛŽ 
for i, k in enumerate( np. linspace( 0, len( x) - 1, n) . astype( int) ) : 
plt. subplot( 1, n, i + 1) ; plt. imshov( x[k). squeeze() , cmap=" gray") 
plt. title( f" ID (y[k) )", fontsize=8) ; plt. axis(" off") 
plt. suptitle( title) ; plt. shov() 
def shov_pairs( pairs, labels, n=5) : 
“““Shou n posiíive and n negaíive pairs. “““ 
pos = np. vhere( labels == 1) [0) [: n) ; neg = np. vhere( labels == 0) [0) [: n) 
fig, ax = plt. subplots( 2, n, figsize=( 2. 6 * n, 5))  
for rov, ( group, name) in enumerate([( pos, " Positive ( 1) ") , ( neg, " Negative ( 0) ") ) ) : 
for col, k in enumerate( group) : 
ax[rov, col). imshov( np. hstack([pairs[k, 0). squeeze() , pairs[k, 1). squeeze() ) ) , cmap=" gray") 
ax[rov, col). set_title( name, fontsize=9) ; ax[rov, col). axis(" off") 
plt. tight_layout() ; plt. shov() 
1 Û8 
1 Û9 
140 
141 
142 
14Û 
144 
145 
14Ò 
14Ž 
148 
149 
150 
151 
152 
15Û 
154 
155 
15Ò 
15Ž 
158 
159 
1 Ò0 
1 Ò1 
1 Ò2 
1 ÒÛ 
1 Ò4 
1 Ò5 
1 ÒÒ 
1 ÒŽ 
 
# 
modet parís 
def create_shared_netvork( input_shape=INPUT_SHAPE) : 
“““Shared €JJ feaíure ezíracíor -ž 128-d embedding. “““ 
return models. Sequential([ 
layers. Input( shape=input_shape) , 
layers. Conv2D( 64, ( 3, 3) , activation=" relu") , 
layers. MaxPooling2D() , 
layers. Conv2D( 64, ( 3, 3) , activation=" relu") , 
layers. Flatten() , 
layers. Dense( 128,  activation=" sigmoid") , 
) , name=" shared_cnn" ) 
def euclidean_distance( vects) : 
a, b = vects 
s = tf. reduce_sum( tf. square( a - b) , axis=1, keepdims=True) 
return tf. sqrt( tf. maximum( s, 1e-7))  
def contrastive_loss( y_true, y_pred, margin=1. 0) : 
“““y_ írue: 1 = same person, 0 = differení. y_pred: Euctidean disíance. “““ 
y_true = tf. reshape( tf. cast( y_true, tf. float32) , [-1) ) 
d = tf. reshape( y_pred, [-1) ) 
return tf. reduce_mean( y_true * tf. square( d) + ( 1 - y_true) * tf. square( tf. maximum( margin - d, 0. 0)))  
def accuracy( y_true, y_pred, threshold=0. 5) : 
“““Pair is predicíed ’same’ uhen disíance I íhreshotd. “““ 
y_true = tf. reshape( tf. cast( y_true, tf. float32) , [-1) ) 
d = tf. reshape( y_pred, [-1) ) 
return tf. reduce_mean( tf. cast( tf. equal( y_true, tf. cast( d í threshold, tf. float32)) , tf. float32))  
1 Ò8 
1 Ò9 
1 Ž0 
1 Ž1 
1 Ž2 
1 ŽÛ 
1 Ž4 
1 Ž5 
1 ŽÒ 
1 ŽŽ 
1 Ž8 
1 Ž9 
180 
181 
182 
18Û 
184 
185 
18Ò 
18Ž 
188 
189 
190 
191 
192 
19Û 
194 
195 
 
%%vritefile siamese_nn. py 
“““siamese_ nn. py - buitd, írain, evatuaíe and save íhe Siamese Jeurat Jeíuork. “““ 
import j son 
import numpy as np 
import matplotlib. pyplot as plt 
from tensorflov. keras import layers, models, optimizers 
from utils import ( INPUT_SHAPE, DATASET_DIR, MODEL_PATH, WEIGHTS_PATH, THRESH_PATH, 
get_data, create_pairs, create_shared_netvork, 
euclidean_distance, contrastive_loss, accuracy) 
def build_siamese( input_shape=INPUT_SHAPE) : 
“““Yuo inpuís -ž SAJE shared €JJ (shared ueighís) -ž Euctidean disíance. “““ 
shared = create_shared_netvork( input_shape) 
in_a = layers. Input( shape=input_shape, name=" input_1") 
in_b = layers. Input( shape=input_shape, name=" input_2") 
dist = layers. Lambda( euclidean_distance, output_shape=( 1, ) , name=" distance") ( 
[shared( in_a) , shared( in_b) ) ) 
return models. Model([in_a, in_b) , dist, name=" siamese_netvork") , shared 
def best_threshold( distances,  labels) : 
“““Pick íhe disíance íhreshotd uiíh íhe highesí pair accuracy on vatidaíion daía. “““ 
cands = np. linspace( distances. min() , distances. max() , 300) 
accs = [np. mean((distances í t) == ( labels == 1)) for t in cands) 
return float( cands[int( np. argmax( accs) ) ) ) , float( max( accs))  
def plot_history( h) : 
fig, ax = plt. subplots( 1, 2, figsize=( 10, 3. 5))  


===== SOURCE PDF PAGE 16 =====

16 
 
 
 
19Ò 
19Ž 
198 
199 
200 
201 
202 
20Û 
204 
205 
20Ò 
20Ž 
208 
209 
210 
211  
212 
21 Û 
214 
215 
21 Ò 
21 Ž 
218 
219 
220 
221 
222 
22Û 
224 
225 
22Ò 
ax[0). plot( h. history[" loss") , label=" train") ; ax[0). plot( h. history[" val_loss") , label=" val") 
ax[0). set_title(" Contrastive loss") ; ax[0) . set_xlabel(" epoch") ; ax[0). legend() 
ax[1). plot( h. history[" accuracy") , label=" train") ; ax[1). plot( h. history[" val_accuracy") , label=" val") 
ax[1). set_title(" Accuracy") ; ax[1). set_xlabel(" epoch") ; ax[1). legend() 
plt. tight_layout() ; plt. shov() 
def train( epochs=10, batch_size=128, pairs_per_image=5) : 
x_tr, y_tr, x_te, y_te, _ = get_data( DATASET_DIR) 
tr_pairs, tr_lab = create_pairs( x_tr, y_tr, pairs_per_image, seed=0) 
te_pairs, te_lab = create_pairs( x_te, y_te, pairs_per_image, seed=1) 
model, shared = build_siamese() 
model. compile( loss=contrastive_loss,  optimizer=optimizers. Adam() ,  metrics=[accuracy) ) 
model. summary() 
hist = model. fit([tr_pairs[: , 0) , tr_pairs[: , 1)) , tr_lab, 
batch_size=batch_size, epochs=epochs, 
validation_data=([te_pairs[: , 0) , te_pairs[: , 1)) , te_lab))  
model. save( MODEL_PATH) 
# siamese_ nn. h5 (required detiverabte) 
shared. save_veights( WEIGHTS_PATH) 
# backup used by íhe recogniíion modute 
 
d = model. predict([te_pairs[: , 0) , te_pairs[: , 1)) , verbose=0) . ravel() 
thr, acc = best_threshold( d, te_lab) 
j son. dump((" threshold":  thr,  " val_accuracy":  acc),  open( THRESH_PATH,  " v")) 
print( f"\nSelected threshold = (thr:. 4f)  ( validation pair accuracy = (acc:. 3f)) ") 
return model, shared, hist, ( te_pairs, te_lab, d, thr) 
if __name__ == " __main__": 
train() 
22Ž 
228 
229 
2Û0 
2Û1 
2Û2 
2ÛÛ 
2Û4 
2Û5 
2ÛÒ 
2ÛŽ 
2Û8 
2Û9 
240 
241 
242 
24Û 
244 
245 
24Ò 
24Ž 
248 
249 
250 
251 
252 
25Û 
254 
255 
 
25Ò 
25Ž 
258 
259 
2Ò0 
2Ò1 
2Ò2 
2ÒÛ 
2Ò4 
2Ò5 
2ÒÒ 
2ÒŽ 
 
%%vritefile face_detection. py 
“““face_ deíecíion. py - Piota-Jones (saar cascade) deíecíion + €otab-friendty uebcam capíure. “““ 
import base64, time 
import numpy as np 
import cv2 
from utils import preprocess_face 
CASCADE = cv2. CascadeClassifier( cv2. data. haarcascades + " haarcascade_frontalface_default. xml") 
try: 
from google. colab. output import eval_j s 
from google. colab. patches import cv2_imshov 
from IPython. display import display, Javascript 
IN_COLAB = True 
except ImportError: 
IN_COLAB = False 
_JS = “““ 
async funcíion capíure(n, iníervatJs) f 
consí div = documení. creaíeEtemení(’div’); 
consí tabet = documení. creaíeEtemení(’div’); 
consí video = documení. creaíeEtemení(’video’); 
video. síyte. uidíh = ’320pz’; video. síyte. disptay = ’btock’; 
div. append€hitd(tabet); div. append€hitd(video); documení. body. append€hitd(div); 
consí síream = auaií navigaíor. mediaDevices. geíYserJedia(fvideo: írueI); 
video. srcObjecí = síream; auaií video. ptay(); 
googte. cotab. ouípuí. seíIframeseighí(documení. documeníEtemení. scrottseighí,  írue); 
for (teí s = 2; s ž 0; s--) f tabet. innerYezí = ’Seí ready. .. ’ + s; auaií neu Promise(r =ž seíYimeouí(r 
, 1000)); I 
consí canvas = documení. creaíeEtemení(’canvas’); 
canvas. uidíh = video. videolidíh; canvas. heighí = video. videoseighí; 
consí ouí = f]; 
for (teí i = 0; i I n; i++) f 
tabet. innerYezí = ’€apíuring ’ + (i + 1) + ’,I’ + n + ’ - move your head stighíty’; 
canvas. geí€oníezí(’2d’). drauImage(video, 0, 0); 
ouí. push(canvas. íoDaíaYRL(’image,Ijpeg’, 0. 92)); 
auaií neu Promise(r =ž seíYimeouí(r, iníervatJs)); 
I 
síream. geíPideoYracks()f0]. síop(); div. remove(); 
reíurn ouí; 
I 


===== SOURCE PDF PAGE 17 =====

17 
 
 
 
2Ò8 
2Ò9 
2Ž0 
2Ž1 
2Ž2 
2ŽÛ 
2Ž4 
2Ž5 
2ŽÒ 
2ŽŽ 
2Ž8 
2Ž9 
280 
281 
282 
28Û 
284 
285 
28Ò 
28Ž 
288 
289 
290 
291 
292 
29Û 
294 
295 
29Ò 
29Ž 
298 
299 
Û00 
Û01 
Û02 
Û0Û 
Û04 
Û05 
Û0Ò 
Û0Ž 
Û08 
Û09 
Û10 
Û11 
Û12 
Û1 Û 
Û14 
Û15 
Û1 Ò 
Û1 Ž 
Û18 
Û19 
Û20 
Û21 
Û22 
Û2Û 
Û24 
Û25 
Û2Ò 
Û2Ž 
Û28 
“““ 
 
def capture_frames( n=1,  interval=0. 6) : 
“““€apíure n BSR frames from íhe uebcam. €otab: brouser uebcam; tocat: cv2. Pideo€apíure. “““ 
if IN_COLAB: 
display( Javascript( _JS))  
data = eval_j s( f" capture((n), (int( interval * 1000) )) ") 
frames = [) 
for d in data: 
buf = np. frombuffer( base64. b64decode( d. split(", ") [1) ) , np. uint8) 
frames. append( cv2. imdecode( buf, cv2. IMREAD_COLOR))  
return frames 
cap = cv2. VideoCapture( 0) ; frames = [) 
for _ in range( n) : 
ok, f = cap. read() 
if ok: frames. append( f) 
time. sleep( interval) 
cap. release() 
return frames 
def detect_faces( frame) : 
“““Reíurn tisí of (z, y, u, h) face bozes found in a BSR frame. “““ 
gray = cv2. cvtColor( frame, cv2. COLOR_BGR2GRAY) 
boxes = CASCADE. detectMultiScale( gray, scaleFactor=1. 2, minNeighbors=5, minSize=( 60, 60)) 
return [tuple( int( v) for v in b) for b in boxes) 
def crop_face( frame, box) : 
“““€rop a face boz, converí ío grayscate, resize ío 112z92, normatise -ž (112, 92, 1). “““ 
x, y, v, h = box 
gray = cv2. cvtColor( frame[y: y + h, x: x + v) , cv2. COLOR_BGR2GRAY) 
return preprocess_face( gray) 
def detect_and_crop( frame) : 
“““Largesí face onty. Reíurns (face_ array or Jone, boz or Jone, number_ of_faces). “““ 
boxes = detect_faces( frame) 
if not boxes: 
return None, None, 0 
box = max( boxes, key=lambda b: b[2) * b[3) ) 
return crop_face( frame, box) , box, len( boxes) 
def drav_box( frame, box, text="", color=( 0, 255, 0)) : 
x, y, v, h = box 
cv2. rectangle( frame, ( x, y) , ( x + v, y + h) , color, 2) 
if text: 
cv2. putText( frame, text, ( x, max( y - 8, 15)) , cv2. FONT_HERSHEY_SIMPLEX, 0. 6, color, 2) 
return frame 
def shov( frame) : 
if IN_COLAB: cv2_imshov( frame) 
else: cv2. imshov(" frame", frame) ; cv2. vaitKey( 1) 
def demo_detection() : 
“““Yask 6 demo: capíure one frame, drau bounding bozes, shou cropped face. “““ 
frame = capture_frames( 1) [0) 
boxes = detect_faces( frame) 
for b in boxes: drav_box( frame, b, " face") 
shov( frame) 
print( f"(len( boxes) ) face( s) detected" if boxes else " No face detected") 
face, _, _ = detect_and_crop( frame) 
if face is not None: shov((face. squeeze() * 255) . astype(" uint8"))  
Û29 
ÛÛ0 
ÛÛ1 
ÛÛ2 
ÛÛÛ 
ÛÛ4 
ÛÛ5 
ÛÛÒ 
ÛÛŽ 
ÛÛ8 
ÛÛ9 
Û40 
%%vritefile database. py 
“““daíabase. py - SQLiíe síorage for regisíered users and íheir face embeddings. “““ 
import os, shutil, sqlite3 
import numpy as np 
from utils import DB_PATH, REG_DIR 
def _conn() : 
os. makedirs( os. path. dirname( DB_PATH) , exist_ok=True) 
return sqlite3. connect( DB_PATH) 
def init_db() : 


===== SOURCE PDF PAGE 18 =====

18 
 
 
 
Û41 
Û42 
Û4Û 
Û44 
Û45 
Û4Ò 
Û4Ž 
Û48 
Û49 
Û50 
Û51 
Û52 
Û5Û 
Û54 
Û55 
Û5Ò 
Û5Ž 
Û58 
Û59 
ÛÒ0 
ÛÒ1 
ÛÒ2 
ÛÒÛ 
ÛÒ4 
ÛÒ5 
ÛÒÒ 
ÛÒŽ 
ÛÒ8 
ÛÒ9 
ÛŽ0 
ÛŽ1 
ÛŽ2 
ÛŽÛ 
ÛŽ4 
ÛŽ5 
ÛŽÒ 
ÛŽŽ 
ÛŽ8 
ÛŽ9 
Û80 
Û81 
Û82 
Û8Û 
Û84 
Û85 
Û8Ò 
Û8Ž 
Û88 
Û89 
Û90 
Û91 
Û92 
vith _conn() as c: 
c. execute(“““€REAYE YABLE IF JOY EXISYS users( 
id IJYESER PRIJARY KEY AYYOIJ€REJEJY, 
name YEXY YJIQYE JOY JYLL, 
regisíered_ aí YEXY DEFAYLY €YRREJY_ YIJESYAJP)“““) 
c. execute(“““€REAYE YABLE IF JOY EXISYS embeddings( 
id IJYESER PRIJARY KEY AYYOIJ€REJEJY, 
user_id IJYESER JOY JYLL, vecíor BLOB JOY JYLL)“““) 
def user_exists( name) : 
vith _conn() as c: 
return c. execute(" SELECT 1 FROM users WHERE name=?", ( name, )) . fetchone() is not None 
def add_user( name,  embeddings) : 
“““embeddings: array (k, 128). Reíurns íhe neu user id. “““ 
init_db() 
if user_exists( name) : 
raise ValueError( f" User ' (name)' already exists") 
vith _conn() as c: 
uid = c. execute(" INSERT INTO users( name) VALUES (?) ", ( name, )) . lastrovid 
c. executemany(" INSERT INTO embeddings( user_id, vector) VALUES (?, ?) ", 
[( uid, np. asarray( e, dtype=" float32") . tobytes()) for e in embeddings) ) 
return uid 
def get_all_users() : 
“““Lisí of (name, array (k, 128)). “““ 
init_db() 
out = [) 
vith _conn() as c: 
for uid, name in c. execute(" SELECT id, name FROM users ORDER BY id") . fetchall() : 
rovs = c. execute(" SELECT vector FROM embeddings WHERE user_id=?", ( uid, )) . fetchall() 
out. append(( name, np. array([np. frombuffer( r[0) , dtype=" float32") for r in rovs) )))  
return out 
def list_users() : 
“““Lisí of (id, name, regisíered_ aí, n_embeddings). “““ 
init_db() 
vith _conn() as c: 
return c. execute(“““SELE€Y u. id, u. name, u. regisíered_ aí, €OYJY(e. id) 
FROJ users u LEFY JOIJ embeddings e OJ e. user_id=u. id 
SROYP BY u. id ORDER BY u. id“““) . fetchall() 
def delete_user( name) : 
init_db() 
vith _conn() as c: 
rov = c. execute(" SELECT id FROM users WHERE name=?", ( name, )) . fetchone() 
if not rov: return False 
c. execute(" DELETE FROM embeddings WHERE user_id=?", ( rov[0) , ))  
c. execute(" DELETE FROM users WHERE id=?", ( rov[0) , ) ) 
shutil. rmtree( os. path. j oin( REG_DIR, name) , ignore_errors=True) 
return True 
Û9Û 
Û94 
Û95 
Û9Ò 
Û9Ž 
Û98 
Û99 
400 
401 
402 
40Û 
404 
405 
40Ò 
40Ž 
408 
409 
410 
411  
412 
41 Û 
%%vritefile face_recognition_system. py 
“““face_ recogniíion_ sysíem. py - toad modet, embed faces, compare, auíheníicaíe. “““ 
import j son, os 
import numpy as np 
import cv2 
import tensorflov as tf 
from utils import ( MODEL_PATH, WEIGHTS_PATH, THRESH_PATH, create_shared_netvork, 
euclidean_distance, contrastive_loss, accuracy) 
from face_detection import capture_frames, detect_faces, crop_face, drav_box, shov 
from database import get_all_users 
_shared = None 
def load_embedding_model() : 
“““Load írained Siamese modet and reíurn iís shared €JJ (128-d embedding ezíracíor). “““ 
global _shared 
if _shared is None: 
try: 
full = tf. keras. models. load_model( 
MODEL_PATH, safe_mode=False, compile=False, 


===== SOURCE PDF PAGE 19 =====

19 
 
 
 
414 
415 
41 Ò 
41 Ž 
418 
419 
420 
421 
422 
42Û 
424 
425 
42Ò 
42Ž 
428 
429 
4Û0 
4Û1 
4Û2 
4ÛÛ 
4Û4 
4Û5 
4ÛÒ 
4ÛŽ 
4Û8 
4Û9 
440 
441 
442 
44Û 
444 
445 
44Ò 
44Ž 
448 
449 
450 
451 
452 
45Û 
454 
455 
45Ò 
45Ž 
458 
459 
4Ò0 
4Ò1 
4Ò2 
4ÒÛ 
4Ò4 
4Ò5 
4ÒÒ 
4ÒŽ 
custom_obj  ects=(" euclidean_distance":        euclidean_distance, 
" contrastive_loss": contrastive_loss, " accuracy": accuracy)) 
_shared = full. get_layer(" shared_cnn" ) 
except Exception as e: 
# fattback: rebuitd + toad saved ueighís 
print(" Full-model load failed, using saved veights instead: ", type( e) . __name__) 
_shared = create_shared_netvork() ; _shared. load_veights( WEIGHTS_PATH) 
return _shared 
def get_embeddings( faces) : 
“““faces: array (k, 112, 92, 1) -ž (k, 128). “““ 
return load_embedding_model() . predict( np. asarray( faces) , verbose=0) 
def get_threshold( default=0. 5) : 
if os. path. exists( THRESH_PATH) : 
return j son. load( open( THRESH_PATH)) [" threshold") 
return default 
def verify( embedding, users, threshold) : 
“““€ompare one embedding uiíh every regisíered user (mean of íhe 3 ctosesí references). 
Reíurns (name or Jone, besí_disíance, fname: disíanceI). “““ 
scores = () 
for name, E in users: 
d = np. sort( np. linalg. norm( E - embedding, axis=1)) 
scores[name) = float( d[: 3). mean())  
if not scores: 
return None, float(" inf") , scores 
best = min( scores, key=scores. get) 
return ( best if scores[best) í threshold else None) , scores[best) , scores 
def run_recognition( num_frames=1, threshold=None) : 
“““€apíure frames from íhe uebcam and auíheníicaíe every face found. “““ 
users = get_all_users() 
if not users: 
print(" No registered users. Register someone first. ") ; return 
thr = get_threshold()  if threshold is None else threshold 
print( f" Decision threshold T = (thr:. 4f)") 
for frame in capture_frames( num_frames, interval=1. 0) : 
boxes = detect_faces( frame) 
if not boxes: 
print(" No face detected in frame - please face the camera. ") ; shov( frame) ; continue 
if len( boxes) 3 1: 
print( f"(len( boxes) ) faces detected - authenticating each one. ") 
for b in boxes: 
emb = get_embeddings([crop_face( frame, b) ) ) [0) 
name, dist, scores = verify( emb, users, thr) 
print(" Distances: ", (k: round( v, 3) for k, v in scores. items() )) 
if name: 
print( f" AUTHENTICATED: (name) ( distance (dist:. 3f) í (thr:. 3f)) ") 
drav_box( frame, b, f"(name) d=(dist:. 2f)", ( 0, 255, 0))  
else: 
print( f" UNKNOWN USER ( closest distance (dist:. 3f) 3= (thr:. 3f)) ") 
drav_box( frame, b, f" Unknovn d=(dist:. 2f)", ( 0, 0, 255))  
shov( frame) 
4Ò8 
4Ò9 
4Ž0 
4Ž1 
4Ž2 
4ŽÛ 
4Ž4 
4Ž5 
4ŽÒ 
4ŽŽ 
4Ž8 
4Ž9 
480 
481 
482 
48Û 
484 
485 
48Ò 
 
%%vritefile onboarding. py 
“““onboarding. py - regisíer a neu user from uebcam images. “““ 
import os 
import numpy as np 
import cv2 
from utils import REG_DIR 
from face_detection import capture_frames, detect_and_crop, drav_box, shov 
from face_recognition_system import get_embeddings 
from database import init_db, add_user, user_exists 
def register_user( name, n_images=10) : 
init_db() 
name = name. strip() 
if not name: 
print(" Name cannot be empty. ") ; return False 
if user_exists( name) : 
print( f" User ' (name)' is already registered. ") ; return False 


===== SOURCE PDF PAGE 20 =====

20 
 
 
 
48Ž 
488 
489 
490 
491 
492 
49Û 
494 
495 
49Ò 
49Ž 
498 
499 
 
500 
501 
502 
50Û 
 
504 
505 
frames = capture_frames( n_images, interval=0. 6) 
faces, folder = [) , os. path. j oin( REG_DIR, name) 
os. makedirs( folder, exist_ok=True) 
for i, f in enumerate( frames) : 
face, box, n_faces = detect_and_crop( f) 
if face is None: 
print( f"  frame (i + 1): no face detected - skipped") ; continue 
if n_faces 3 1: 
print( f"  frame (i + 1): (n_faces) faces, using the largest") 
faces. append( face) 
cv2. imvrite( os. path. j oin( folder, f"(i + 1). png" ) , ( face. squeeze() * 255) . astype(" uint8")) 
if len( faces) í 3: 
print( f" Registration failed: only (len( faces) ) usable face image( s) . Try again vith better 
lighting. ") 
return False 
emb = get_embeddings( np. array( faces)) 
# (k, 128) 
add_user( name, emb) 
print( f" Registration successful: ' (name)' stored vith (len( faces) ) embeddings of size (emb. shape[1) ). " 
) 
return True 
50Ò 
50Ž 
508 
509 
510 
511  
512 
51 Û 
514 
515 
51 Ò 
51 Ž 
518 
519 
520 
521 
522 
52Û 
524 
525 
52Ò 
52Ž 
528 
529 
5Û0 
5Û1 
5Û2 
5ÛÛ 
5Û4 
5Û5 
5ÛÒ 
5ÛŽ 
5Û8 
5Û9 
540 
541 
542 
54Û 
544 
545 
54Ò 
54Ž 
548 
549 
550 
551 
552 
55Û 
554 
 
%%vritefile app. py 
“““app. py - menu-driven appticaíion (Ykiníer does noí run in €otab, so a íezí menu is used). “““ 
import os 
from utils import MODEL_PATH 
from database import init_db, list_users, delete_user 
from onboarding import register_user 
from face_recognition_system import run_recognition,  get_threshold 
MENU = “““ 
========== FA€E RE€OSJIYIOJ SYSYEJ ========== 
1. some 
2. Regisíer Jeu Yser 
3. Síarí Face Recogniíion 
ț. Pieu Regisíered Ysers 
5. Deteíe Regisíered Yser 
6. Ezií Appticaíion 
“““ 
def home() : 
print("\nSiamese Neural Netvork - Face Verification System") 
print(" Model file : ", " found" if os. path. exists( MODEL_PATH) else " NOT FOUND ( train first) ") 
print(" Threshold : ", round( get_threshold() , 4))  
print(" Users 
: ", len( list_users() ))  
def viev_users() : 
rovs = list_users() 
if not rovs: print(" No registered users. ") ; return 
print( f"(' ID' : í4)(' Name' : í20)(' Registered at' : í22)(' Embeddings' )") 
for r in rovs: print( f"(r[0): í4)(r[1): í20)(r[2): í22)(r[3) )") 
def main() : 
init_db() 
vhile True: 
print( MENU) 
c = input(" Enter choice ( 1-6) : ") . strip() 
if c == " 1": home() 
elif c == " 2": register_user( input(" Enter name/ID: "))  
elif c == " 3": run_recognition( num_frames=int( input(" Frames to check ( e. g. 3) : ") or 1)) 
elif c == " 4": viev_users() 
elif c == " 5": 
n = input(" Name to delete: ") . strip() 
print(" Deleted. " if delete_user( n) else " User not found. ") 
elif c == " 6": print(" Goodbye. ") ; break 
else: print(" Invalid choice. ") 
if __name__ == " __main__": 
main() 
555 
55Ò 
55Ž 
 
import numpy as np, utils 
x_tr, y_tr, x_te, y_te, people = utils. get_data() 


===== SOURCE PDF PAGE 21 =====

 
21 
 
 
 
558 
 
559 
5Ò0 
5Ò1 
5Ò2 
5ÒÛ 
 
5Ò4 
5Ò5 
print(' Train: ' , x_tr. shape, ' Test: ' , x_te. shape, ' I train ids: ' , len( np. unique( y_tr)) , ' test ids: ' , len( np 
. unique( y_te)))  
utils. shov_samples( x_tr, y_tr, 10) 
tr_pairs, tr_lab, tr_ids = utils. create_pairs( x_tr, y_tr, pairs_per_image=5, seed=0, return_ids=True) 
te_pairs, te_lab = utils. create_pairs( x_te, y_te, pairs_per_image=5, seed=1) 
print(' Train pairs: ' , tr_pairs. shape, ' I positives: ' , int( tr_lab. sum()) , ' negatives: ' , int((1 - tr_lab) . 
sum()))  
utils. shov_pairs( tr_pairs, tr_lab, n=5) 
5ÒÒ 
5ÒŽ 
5Ò8 
5Ò9 
5Ž0 
5Ž1 
5Ž2 
5ŽÛ 
5Ž4 
5Ž5 
 
5ŽÒ 
 
import siamese_nn 
shared = utils. create_shared_netvork() 
shared. summary() 
print(' Trainable parameters in shared CNN: ' , shared. count_params())  
print(' Embedding shape for one face: ' , shared. predict( x_tr[: 1) , verbose=0) . shape) 
model, _ = siamese_nn. build_siamese() 
model. summary() 
print(' Distances for 5 pairs: ' , model. predict([tr_pairs[: 5, 0) , tr_pairs[: 5, 1)) , verbose=0) . ravel() , ' I 
labels: ' , tr_lab[: 5) ) 
5ŽŽ 
5Ž8 
5Ž9 
580 
 
model, shared, hist, ( te_pairs, te_lab, te_dist, thr) = siamese_nn. train( epochs=10, batch_size=128) 
siamese_nn. plot_history( hist) 
581 
582 
58Û 
584 
585 
58Ò 
58Ž 
588 
589 
590 
591 
 
# Evatuaíion + effecí of íhe simitariíy íhreshotd (for íhe reporí) 
from sklearn. metrics import roc_auc_score, confusion_matrix 
print(' ROC-AUC: ' , round( roc_auc_score( te_lab, -te_dist) , 4))  
print(' Confusion matrix 8 chosen threshold: \n' , confusion_matrix( te_lab, ( te_dist í thr) . astype( int))) 
print( f"\n(' T' : 36) (' accuracy' : 39) (' FAR' : 37) (' FRR' : 37)") 
for t in np. linspace( te_dist. min() , te_dist. max() , 9) [1: -1): 
pred = te_dist í t 
far = np. mean( pred[te_lab == 0) ) ; frr = np. mean(*pred[te_lab == 1) ) 
print( f' (t: 6. 3f) (np. mean( pred == ( te_lab == 1) ) : 9. 3f) (far: 7. 3f) (frr: 7. 3f)' ) 
592 
59Û 
594 
595 
 
import face_detection 
face_detection. demo_detection() 
59Ò 
59Ž 
598 
599 
 
import onboarding 
onboarding. register_user( input(' Enter name/ID: ' ) , n_images=10) 
Ò00 
Ò01 
Ò02 
Ò0Û 
 
import database 
database. list_users() 
Ò04 
Ò05 
Ò0Ò 
Ò0Ž 
import face_recognition_system as frs 
frs. run_recognition( num_frames=1) 
Ò08 
Ò09 
Ò10 
Ò11  
import app 
app. main() 
Ò12 
Ò1 Û 
Ò14 
Ò15 
Ò1 Ò 
Ò1 Ž 
 
Ò18 
 
Ò19 
 
Ò20 
Ò21 
Ò22 
Ò2Û 
Ò24 
import pandas as pd 
ids = tr_ids 
rovs = [) 
def tc( i, desc, exp, actual, ok) : rovs. append([i, desc, exp, actual, ' Pass' if ok else ' Fail' ) ) 
tc(' TC01' , ' Load face dataset' , ' Images and labels loaded' , f' (len( x_tr) +len( x_te) ) images, (len( people) ) 
people' , len( x_tr) + len( x_te) == 400) 
tc(' TC02' , ' Generate positive pairs' , ' Same person, label=1' , ' all same-id' , all( a == b for ( a, b) , l in 
zip( ids, tr_lab) if l == 1))  
tc(' TC03' , ' Generate negative pairs' , ' Different people, label=0' , ' all different-id' , all( a ! = b for ( a, 
b) , l in zip( ids, tr_lab) if l == 0))  
emb = shared. predict( x_tr[: 2) , verbose=0) 
tc(' TC04' , ' Generate feature vectors' , ' 128-d vectors' , str( emb. shape) , emb. shape[1) == 128) 
d = model. predict([tr_pairs[: 10, 0) , tr_pairs[: 10, 1)) , verbose=0) 
tc(' TC05' , ' Euclidean distance' , ' One distance per pair' , str( d. shape) , d. shape == ( 10, 1))  
tc(' TC06' , ' Train Siamese model' , ' Loss and accuracy recorded' , f" loss=(hist. history[' loss' ) [-1):. 4f), acc 
