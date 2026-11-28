"""Raw PDF text extraction, NOT verified runnable Python.
PDF font/OCR extraction can corrupt identifiers, punctuation and indentation.
Use source_code_extracted.txt and the original PDF pages to verify before running.
"""


===== SOURCE PDF PAGE 17 =====

 
17 
 
 
44  print(" CPU Available: ", tf. config. list_physical_devices(' CPU' ) ) 
45 
46 
4Ž  SEED = 42 
48 
49 np. random. seed( SEED) 
50 random. seed( SEED) 
51  tf. random. set_seed( SEED) 
52 
53 
54  V0CAB_SIZE = 10000 
55  MAX_LEN = 100 
56  EMBEDDING_DIM = 128 
5Ž 
58  BATCH_SIZE = 64 
59  EP0CHS = 10 
60 
61  VALIDATI0N_SIZE = 0. 20 
62 
63 
64  from keras. datasets import imdb 
65 
66  ( X_train, y_train) , ( X_test, y_test) = imdb. load_data( num_vords=10000) 
6Ž 
68 
69  ( X_train, y_train) , ( X_test, y_test) = imdb. load_data( 
Ž0 
num_vords=V0CAB_SIZE 
Ž1  ) 
Ž2 
Ž3 
Ž4 print(" Training samples: ", len( X_train)) 
Ž5  print(" Testing samples: ", len( X_test)) 
Ž6 
ŽŽ  print(" First reviev: ", X_train[0) ) 
Ž8  print(" First label: ", y_train[0) ) 
Ž9 
80 
81  train_lengths = [len( reviev) for reviev in X_train) 
82  test_lengths = [len( reviev) for reviev in X_test) 
83 
84  print(" Number of training samples: ", len( X_train))  
85  print(" Number of testing samples: ", len( X_test))  
86 
8Ž  print("\nTraining sequence statistics") 
88  print(" Minimum length: ", min( train_lengths))  
89  print(" Maximum length: ", max( train_lengths))  
90  print(" Mean length: ", np. mean( train_lengths))  
91  print(" Median length: ", np. median( train_lengths))  
92 
93 
94  positive_count = np. sum( y_train == 1) 
95  negative_count = np. sum( y_train == 0) 
96 
9Ž  print(" Positive revievs: ", positive_count) 
98  print(" Negative revievs: ", negative_count) 
99 
100 
101 
102 
103 
104 
105 
106 
10Ž 
108 
109 
110 
111  
112 
113 
 
plt. figure( figsize=( 6, 4))  
plt. bar( 
[" Negative", " Positive") , 
[negative_count, positive_count) 
) 
plt. xlabel(" Sentiment") 
plt. ylabel(" Number of Revievs") 
plt. title(" IMDb Training Dataset Class Distribution") 
plt. shov() 
114 
115  lengths = np. array( train_lengths) 
116 


===== SOURCE PDF PAGE 18 =====

 
18 
 
 
 
11 Ž 
118 
119 
120 
121 
122 
123 
124 
125 
126 
less_50 = np. sum( lengths í 50) 
betveen_50_100 = np. sum((lengths 3= 50) 8 ( lengths í= 100))  
betveen_100_200 = np. sum((lengths 3 100) 8 ( lengths í= 200))  
greater_200 = np. sum( lengths 3 200) 
print(" í 50 vords: ", less_50) 
print(" 50-100 vords: ", betveen_50_100) 
print(" 100-200 vords: ", betveen_100_200) 
print(" 3 200 vords: ", greater_200) 
12Ž 
128 
129 
130 
131 
132 
133 
134 
135 
136 
13Ž 
plt. figure( figsize=( 8, 5)) 
plt. hist( lengths, 
bins=50) 
plt. xlabel(" Reviev Length" ) 
plt. ylabel(" Number of Revievs") 
plt. title(" IMDb Reviev Length Distribution") 
plt. shov() 
138 
139 
140 
141 
142 
143 
144 
145 
146 
14Ž 
148 
149 
150 
151 
152 
 
X_train_padded = pad_sequences( 
X_train, 
maxlen=MAX_LEN, 
padding=' post' , 
truncating=' post' 
) 
X_test_padded = pad_sequences( 
X_test, 
maxlen=MAX_LEN, 
padding=' post' , 
truncating=' post' 
) 
153 
154  print(" X_train shape: ", X_train_padded. shape) 
155  print(" X_test shape: ", X_test_padded. shape) 
156 
15Ž 
158 
159 
160 
161 
162 
163 
164 
165 
 
X_train_final, X_val, y_train_final, y_val = train_test_split( 
X_train_padded, 
y_train, 
test_size=VALIDATI0N_SIZE, 
random_state=SEED, 
stratify=y_train 
) 
166 
16Ž 
168 
169 
1 Ž0 
 
print(" Training: ", X_train_final. shape) 
print(" Validation: ", X_val. shape) 
print(" Testing: ", X_test_padded. shape) 
1 Ž1 
1 Ž2 
1 Ž3 
1 Ž4 
1 Ž5 
1 Ž6 
1 ŽŽ 
1 Ž8 
1 Ž9 
180 
181 
182 
183 
184 
185 
186 
18Ž 
188 
189 
 
from tensorflov. keras import Input 
def build_rnn() : 
model = Sequential([ 
Input( shape=( MAX_LEN, ) ,  dtype=" int32") , 
Embedding( 
input_dim=V0CAB_SIZE, 
output_dim=EMBEDDING_DIM 
) , 
SimpleRNN( 64) , 
Dense( 1,  activation=' sigmoid' ) 
) ) 
model. compile( 
optimizer=' adam' , 


===== SOURCE PDF PAGE 19 =====

 
19 
 
 
190 
loss=' binary_crossentropy' , 
191 
metrics=[' accuracy' ) 
192 
) 
193 
194 
return model 
195 
196 
19Ž 
198 
199 
200 
 
rnn_model = build_rnn() 
rnn_model. summary() 
201 
202 
203 
204 
205 
206 
20Ž 
208 
209 
210 
211  
212 
213 
214 
215 
216 
21 Ž 
218 
219 
220 
221 
222 
223 
 
def build_lstm() : 
model = Sequential([ 
Input( shape=( MAX_LEN, ) ,  dtype=" int32") , 
Embedding( 
input_dim=V0CAB_SIZE, 
output_dim=EMBEDDING_DIM 
) , 
LSTM( 64) , 
Dense( 1,  activation=' sigmoid' ) 
) ) 
model. compile( 
optimizer=' adam' , 
loss=' binary_crossentropy' , 
metrics=[' accuracy' ) 
) 
return model 
224 
225 
226 
22Ž 
228 
 
lstm_model = build_lstm() 
lstm_model. summary() 
229 
230 
231 
232 
233 
234 
235 
236 
23Ž 
238 
239 
240 
241 
242 
243 
244 
245 
246 
24Ž 
248 
249 
250 
251 
252 
253 
 
def build_bilstm() : 
model = Sequential([ 
Input( shape=( MAX_LEN, ) ,  dtype=" int32") , 
Embedding( 
input_dim=V0CAB_SIZE, 
output_dim=EMBEDDING_DIM 
) , 
Bidirectional( 
LSTM( 64) 
) , 
Dense( 1,  activation=' sigmoid' ) 
) ) 
model. compile( 
optimizer=' adam' , 
loss=' binary_crossentropy' , 
metrics=[' accuracy' ) 
) 
return model 
254 
255 
256 
25Ž 
258 
 
bilstm_model = build_bilstm() 
bilstm_model. summary() 
259 
260  def build_gru() : 
261 
model = Sequential([ 
262 
Input( shape=( MAX_LEN, ) ,  dtype=" int32") , 


===== SOURCE PDF PAGE 20 =====

20 
 
 
 
263 
264 
265 
266 
26Ž 
268 
269 
2Ž0 
2Ž1 
2Ž2 
2Ž3 
 
Embedding( 
input_dim=V0CAB_SIZE, 
output_dim=EMBEDDING_DIM 
) , 
GRU( 64) , 
Dense( 1,  activation=' sigmoid' ) 
) ) 
2Ž4 
2Ž5 
2Ž6 
2ŽŽ 
2Ž8 
2Ž9 
280 
281 
model. compile( 
optimizer=' adam' , 
loss=' binary_crossentropy' , 
metrics=[' accuracy' ) 
) 
return model 
282 
283  gru_model = build_gru() 
284 
285  gru_model. summary() 
286 
28Ž 
288 
289 
290 
291 
292 
293 
294 
 
models = ( 
" RNN":  build_rnn() , 
" LSTM": build_lstm() , 
" Bi-LSTM": build_bilstm() , 
" GRU": build_gru() 
) 
295 
296 
29Ž 
298 
299 
300 
301 
 
for name, model in models. items() : 
print("\n" + " =" * 50) 
print( name) 
print(" =" * 50) 
model. summary() 
302 
303 
304 
305 
306 
30Ž 
308 
 
print(" Vocabulary size: ", V0CAB_SIZE) 
print(" Maximum sequence length: ", MAX_LEN) 
print(" Embedding dimension: ", EMBEDDING_DIM) 
print(" Batch  size: ",  BATCH_SIZE) 
print(" Epochs: ", EP0CHS) 
309 
310 
311  
312 
313 
314 
315 
316 
31 Ž 
318 
319 
320 
321 
322 
323 
324 
325 
326 
32Ž 
328 
329 
330 
331 
332 
333 
334 
335 
 
histories = () 
training_times = () 
for name, model in models. items() : 
print("\n" + " =" * 60) 
print( f" TRAINING (name)") 
print(" =" * 60) 
start_time = time. time() 
history = model. fit( 
X_train_final, 
y_train_final, 
validation_data=( X_val, y_val) , 
epochs=EP0CHS, 
batch_size=BATCH_SIZE,  
verbose=1 
) 
elapsed_time = time. time() - start_time 
histories[name) = history 
training_times[name) = elapsed_time 
print( f"\n(name) training completed. ") 


===== SOURCE PDF PAGE 21 =====

21 
 
 
 
336 
33Ž 
338 
print( f" Total training time:  (elapsed_time:. 2f) seconds" ) 
print( f" Average epoch time: (elapsed_time / EP0CHS:. 2f) seconds" ) 
339 
340  for name in models: 
341 
print( 
342 
name, 
343 
" parameters: ", 
344 
models[name). count_params() 
345 
) 
346 
34Ž 
348 
349 
350 
351 
352 
353 
354 
 
for name in models: 
print( 
name, 
" parameters: ", 
models[name). count_params() 
) 
355 
356 
35Ž 
358 
359 
360 
361 
362 
363 
364 
365 
366 
36Ž 
368 
369 
3Ž0 
3Ž1 
3Ž2 
 
test_probabilities = () 
test_predictions = () 
for name, model in models. items() : 
print( f" Predicting vith (name)... ") 
probabilities = model. predict( 
X_test_padded, 
verbose=0 
) . ravel() 
predictions = ( probabilities 3= 0. 5) . astype( int) 
test_probabilities[name) = probabilities 
test_predictions[name) = predictions 
3Ž3 
3Ž4 
3Ž5 
3Ž6 
3ŽŽ 
3Ž8 
3Ž9 
380 
381 
382 
 
print(" First 10 probabilities: ") 
print( test_probabilities[" LSTM") [: 10) ) 
print("\nFirst 10 predictions: ") 
print( test_predictions[" LSTM") [: 10) ) 
print("\nActual labels: ") 
print( y_test[: 10) ) 
383 
384 
385 
386 
38Ž 
388 
389 
390 
391 
392 
393 
394 
395 
396 
39Ž 
398 
399 
400 
401 
402 
403 
404 
405 
406 
40Ž 
 
evaluation_results = [) 
for name in models. keys() : 
y_true = y_test 
y_pred = test_predictions[name) 
accuracy = accuracy_score( y_true, y_pred) 
precision = precision_score( y_true, y_pred) 
recall = recall_score( y_true, y_pred) 
f1 = f1_score( y_true, y_pred) 
evaluation_results. append(( 
" Model":    name, 
" Accuracy":  accuracy, 
" Precision": precision, 
" Recall": recall, 
" F1-Score": f1 
)) 
basic_results_df = pd. DataFrame( evaluation_results) 
basic_results_df 
408 


===== SOURCE PDF PAGE 22 =====

22 
 
 
 
409 
410 
411  
412 
413 
414 
415 
416 
41 Ž 
418 
419 
420 
421 
422 
423 
424 
425 
426 
42Ž 
428 
429 
specificity_results = [) 
for name in models. keys() : 
y_pred = test_predictions[name) 
cm = confusion_matrix( y_test, y_pred) 
tn, fp, fn, tp = cm. ravel() 
specificity = tn / ( tn + fp) 
specificity_results. append(( 
" Model": name, 
" Specificity": specificity 
)) 
specificity_df = pd. DataFrame( specificity_results) 
specificity_df 
430 
431 
432 
433 
434 
435 
436 
43Ž 
 
basic_results_df = basic_results_df. merge( 
specificity_df, 
on=" Model" 
) 
basic_results_df 
438 
439 
440 
441 
442 
443 
444 
445 
446 
44Ž 
448 
449 
450 
451 
452 
453 
454 
455 
456 
45Ž 
458 
459 
460 
461 
 
for name in models. keys() : 
cm = confusion_matrix( 
y_test, 
test_predictions[name) 
) 
plt. figure( figsize=( 5, 4))  
sns. heatmap( 
cm, 
annot=True, 
fmt=" d", 
xticklabels=[" Negative", " Positive") , 
yticklabels=[" Negative", " Positive") 
) 
plt. xlabel(" Predicted") 
plt. ylabel(" Actual") 
plt. title( f"(name) - Confusion Matrix") 
plt. shov() 
462 
463 
464 
465 
466 
46Ž 
468 
469 
4Ž0 
4Ž1 
4Ž2 
4Ž3 
4Ž4 
4Ž5 
4Ž6 
4ŽŽ 
4Ž8 
4Ž9 
480 
481 
 
advanced_results = [) 
for name in models. keys() : 
y_pred = test_predictions[name) 
y_prob = test_probabilities[name) 
mcc = matthevs_corrcoef( y_test, y_pred) 
kappa = cohen_kappa_score( 
y_test, 
y_pred 
) 
roc_auc = roc_auc_score( 
y_test, 
y_prob 
) 


===== SOURCE PDF PAGE 23 =====

23 
 
 
 
482 
483 
484 
485 
486 
48Ž 
488 
489 
490 
491 
492 
493 
494 
495 
496 
49Ž 
498 
499 
500 
pr_auc = average_precision_score( 
y_test, 
y_prob 
) 
advanced_results. append(( 
" Model": name, 
" MCC": mcc, 
" Cohen Kappa": kappa, 
" R0C-AUC": roc_auc, 
" PR-AUC": pr_auc 
)) 
advanced_results_df = pd. DataFrame( 
advanced_results 
) 
advanced_results_df 
501 
502 
503 
504 
505 
506 
50Ž 
508 
509 
510 
511  
512 
513 
514 
515 
516 
51 Ž 
518 
519 
520 
521 
522 
523 
524 
525 
526 
52Ž 
528 
529 
 
probability_results = [) 
for name in models. keys() : 
y_prob = test_probabilities[name) 
logloss = log_loss( 
y_test, 
y_prob 
) 
brier = brier_score_loss( 
y_test, 
y_prob 
) 
probability_results. append(( 
" Model": name, 
" Log Loss": logloss, 
" Brier Score": brier 
)) 
probability_results_df = pd. DataFrame( 
probability_results 
) 
probability_results_df 
530 
531 
532 
533 
534 
535 
536 
53Ž 
538 
539 
540 
541 
542 
543 
544 
 
final_results = ( 
basic_results_df 
. merge( 
advanced_results_df, 
on=" Model" 
) 
. merge( 
probability_results_df, 
on=" Model" 
) 
) 
final_results 
545 
546 
54Ž 
548 
549 
550 
551 
552 
 
pd. set_option( 
" display. max_columns", 
None 
) 
final_results. round( 4) 
553 
554  training_results = [) 


===== SOURCE PDF PAGE 24 =====

24 
 
 
 
555 
556 
55Ž 
558 
559 
560 
561 
562 
563 
564 
565 
566 
56Ž 
568 
569 
5Ž0 
5Ž1 
5Ž2 
5Ž3 
5Ž4 
5Ž5 
5Ž6 
5ŽŽ 
5Ž8 
5Ž9 
580 
581 
for name, model in models. items() : 
total_time = training_times[name) 
training_results. append(( 
" Model": name, 
" Parameters": model. count_params() , 
" Training Time ( sec) ": total_time, 
" Average Epoch Time ( sec) ": total_time / EP0CHS 
)) 
training_results_df = pd. DataFrame( training_results) 
computational_results = training_results_df[ 
[ 
" Model", 
" Parameters", 
" Training Time ( sec) ", 
" Average Epoch Time ( sec) " 
) 
) 
final_results = final_results. merge( 
computational_results,    
on=" Model" 
) 
final_results. round( 4) 
582 
583 
584 
585 
586 
58Ž 
588 
589 
 
final_results.       to_csv( 
" imdb_rnn_model_comparison. csv", 
index=False 
) 
print(" Results saved successfully. ") 
590 
591 
592 
593 
594 
595 
596 
59Ž 
598 
599 
600 
601 
 
best_accuracy_model = final_results. loc[ 
final_results[" Accuracy"). idxmax() , 
" Model" 
) 
best_accuracy = final_results[" Accuracy") . max() 
print(" Best model based on test accuracy: ") 
print( best_accuracy_model) 
print(" Accuracy: ", best_accuracy) 
602 
603 
604 
605 
606 
60Ž 
608 
609 
610 
611  
612 
613 
614 
615 
616 
61 Ž 
618 
619 
620 
621 
622 
623 
624 
625 
626 
62Ž 
 
from sklearn. calibration import calibration_curve 
import matplotlib. pyplot as plt 
plt. figure( figsize=( 8, 6))  
for name in models. keys() : 
fraction_positive, mean_predicted = calibration_curve( 
y_test, 
test_probabilities[name) , 
n_bins=10,    
strategy=" uniform" 
) 
plt. plot( 
mean_predicted, 
fraction_positive, 
marker=" o", 
label=name 
) 
plt. plot( 
[0, 1) , 
[0, 1) , 
linestyle="--", 


===== SOURCE PDF PAGE 25 =====

25 
 
 
 
628 
629  ) 
630 
label=" Perfect Calibration" 
631 
632 
633 
634 
635 
636 
63Ž 
638 
plt. xlabel(" Mean Predicted Probability") 
plt. ylabel(" Fraction of Positives") 
plt. title(" Calibration Curves") 
plt. legend() 
plt. grid( True) 
plt. shov() 
639 
640 
641 
642 
643 
644 
645 
646 
64Ž 
648 
649 
650 
 
vord_index = imdb. get_vord_index() 
reverse_vord_index = ( 
value + 3: key 
for key, value in vord_index. items() 
) 
reverse_vord_index[0) = " íPAD3" 
reverse_vord_index[1) = " íSTART3" 
reverse_vord_index[2) = " íUNK3" 
651 
652 
653 
654 
655 
656 
65Ž 
658 
659 
660 
661 
 
def decode_reviev( encoded_reviev) : 
return " ". j oin( 
reverse_vord_index. get( 
i, 
" íUNK3" 
) 
for i in encoded_reviev 
) 
662 
663 
664 
665 
666 
66Ž 
668 
669 
6Ž0 
6Ž1 
6Ž2 
6Ž3 
6Ž4 
6Ž5 
6Ž6 
6ŽŽ 
6Ž8 
6Ž9 
680 
681 
682 
683 
684 
 
chosen_model = " Bi-LSTM" 
y_pred = test_predictions[chosen_model) 
false_positive_indices = np. vhere( 
( y_test == 0) 8 ( y_pred == 1) 
) [0) 
false_negative_indices = np. vhere( 
( y_test == 1) 8 ( y_pred == 0) 
) [0) 
print( 
" False  Positives: ", 
len( false_positive_indices) 
) 
print( 
" False  Negatives: ", 
len( false_negative_indices) 
) 
685 
686 
68Ž 
688 
689 
690 
691 
692 
693 
694 
695 
696 
69Ž 
698 
699 
Ž00 
 
print(" ===== FALSE P0SITIVES =====") 
for i in false_positive_indices[: 5):  
print("\nIndex: ", i) 
print(" Actual: Negative") 
print(" Predicted: Positive") 
print(" Probability: ", 
test_probabilities[chosen_model) [i) ) 
print( 
" Reviev: ", 
decode_reviev( X_test[i) ) 
) 


===== SOURCE PDF PAGE 26 =====

26 
 
 
 
Ž01 
Ž02 
Ž03 
Ž04 
Ž05 
Ž06 
Ž0Ž 
Ž08 
Ž09 
Ž10 
Ž11 
Ž12 
Ž13 
Ž14 
Ž15 
Ž16 
 
print(" ===== FALSE NEGATIVES =====") 
for i in false_negative_indices[: 5):  
print("\nIndex: ", i) 
print(" Actual: Positive") 
print(" Predicted: Negative") 
print(" Probability: ", 
test_probabilities[chosen_model) [i) ) 
print( 
" Reviev: ", 
decode_reviev( X_test[i) ) 
) 
Ž1 Ž 
Ž18 
Ž19 
final_results. round( 4) 
Ž20 
Ž21 
Ž22 
Ž23 
Ž24 
Ž25 
Ž26 
Ž2Ž 
Ž28 
Ž29 
Ž30 
best_index = final_results[" F1-Score"). idxmax() 
best_model_name = final_results. loc[ 
best_index, 
" Model" 
) 
print(" Best model based on F1-score: ") 
print( best_model_name) 
Ž31 
Ž32 
Ž33 
Ž34 
Ž35 
Ž36 
Ž3Ž 
best_model_results = final_results[ 
final_results[" Model") == best_model_name 
) 
best_model_results. T 
Ž38 
Ž39 
Ž40 
Ž41 
Ž42 
Ž43 
Ž44 
best_model = models[best_model_name) 
best_model. save(" best_imdb_sentiment_model. keras") 
print(" Saved model: ", best_model_name) 
Ž45 
Ž46 
Ž4Ž 
Ž48 
Ž49 
Ž50 
Ž51 
Ž52 
import os 
print( 
" Model file exists: ", 
os. path. exists(" best_imdb_sentiment_model. keras") 
) 
Ž53 
Ž54 
Ž55 
Ž56 
Ž5Ž 
Ž58 
Ž59 
loaded_model = tf. keras. models. load_model( 
" best_imdb_sentiment_model. keras" 
) 
loaded_model. summary() 
Ž60 
Ž61 
Ž62 
Ž63 
Ž64 
Ž65 
Ž66 
Ž6Ž 
test_probability = loaded_model. predict( 
X_test_padded[: 5) , 
verbose=0 
) . ravel() 
print( test_probability) 
Ž68 
Ž69 
ŽŽ0 
ŽŽ1 
ŽŽ2 
ŽŽ3 
vord_index = imdb. get_vord_index() 
def encode_nev_reviev( text) : 
vords = text. lover() . split() 


===== SOURCE PDF PAGE 27 =====

27 
 
 
 
ŽŽ4 
ŽŽ5 
ŽŽ6 
ŽŽŽ 
ŽŽ8 
ŽŽ9 
Ž80 
Ž81 
Ž82 
Ž83 
Ž84 
Ž85 
Ž86 
Ž8Ž 
Ž88 
Ž89 
Ž90 
Ž91 
Ž92 
 
encoded = [) 
for vord in vords: 
index = vord_index. get( vord) 
if index is not None: 
encoded. append( index + 3) 
else: 
encoded. append( 2) # fĆJÑż 
 
return pad_sequences( 
[encoded) , 
maxlen=MAX_LEN, 
padding=" post", 
truncating=" post" 
) 
Ž93 
Ž94 
Ž95 
Ž96 
Ž9Ž 
Ž98 
Ž99 
800 
801 
802 
803 
804 
805 
806 
80Ž 
808 
809 
def predict_sentiment( reviev) : 
sequence = encode_nev_reviev( reviev) 
probability = loaded_model. predict( 
sequence, 
verbose=0 
) [0) [0) 
if probability 3= 0. 5: 
sentiment = " Positive" 
else: 
sentiment = " Negative" 
return sentiment, probability 
810 
811  
812 
813 
814 
815 
816 
81 Ž 
818 
 
reviev = " This movie vas fantastic. I really enj oyed every moment of it. " 
sentiment, probability = predict_sentiment( reviev) 
print(" Reviev: ",    reviev) 
print(" Prediction: ",  sentiment) 
print( f" Confidence: (probability:. 4f)") 
819 
820 
821 
822 
823 
824 
825 
826 
82Ž 
reviev = " This movie vas boring, disappointing and poorly made. " 
sentiment,   probability  =  predict_sentiment( reviev) 
print(" Reviev: ", reviev) 
print(" Prediction: ",  sentiment) 
print( f" Confidence: (probability:. 4f)") 
828 
829  ! pip install -q gradio 
830 
831 
832  import gradio as gr 
833 
834 
835 
836 
83Ž 
838 
839 
840 
841 
842 
843 
844 
845 
 
def sentiment_app( reviev) : 
sentiment, probability = predict_sentiment( reviev) 
if sentiment == " Positive": 
confidence = probability 
else: 
confidence = 1 - probability 
return sentiment, f"(confidence * 100:. 2f)%" 
846 


===== SOURCE PDF PAGE 28 =====

28 
 
 
 
84Ž 
848 
849 
850 
851 
852 
853 
854 
855 
856 
85Ž 
858 
859 
860 
861 
862 
863 
864 
865 
866 
 
 
B Deployment Screenshots 
The following screenshots show the deployed IMDb Movie Review Sentiment Classifier 
(Gradio) application running on new reviews. 
 
Figure 7. A clearly positive review is classified Positive with 99.99% confidence. 
 
Figure 8. A clearly negative review is classified Negative with 100.00% confidence. 
 
 
 
 
 
 
 
 
 
 
 
 
demo. launch() 
 
 
 
