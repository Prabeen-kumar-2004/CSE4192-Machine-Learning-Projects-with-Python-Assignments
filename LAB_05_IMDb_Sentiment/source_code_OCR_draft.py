"""OCR transcription draft from the source-code appendix. NOT verified runnable.
Review and correct OCR substitutions/indentation before execution.
"""

# ===== PDF PAGE 17 =====
44 print(”CPU Available: ”, tf. config. list_physical_devices(’ CPU’ ) )
45
46
4z SEED = 42
48
49 np. random. seed (SEED)
50 random. seed (SEED)
51 tf. random. set_seed (SEED)
52
53
54 VOCAB SIZE = 10000
55 MAX _LEN = 100
56 EMBEDDING DIM = 128
5Z
58 BATCH_SIZE = 64
59 EPOCHS = 10
60
61 VALIDATION SIZE = 0. 20
62
63
64 from keras. datasets import imdb
65
66 (X train, y train), (X_test, y_test) = imdb. load_data(num_vords=10000)
6z
68
e9 (X_train, y_train), (X_test, y_test) = imdb. load_data(
Zo num_vords=VOCAB_ SIZE
a)
22
23
24 print(’Training samples: ”, len(X_train))
zs print(”Testing samples: ”, len(X_test))
26
22 print(“First reviev:”, X_train[0) )
ze print(’First label: ”, y_train[0) )
z9
80
81 train_lengths = [len(reviev) for reviev in X_train)
82 test_lengths = [len(reviev) for reviev in X_test)
83
84 print(’Number of training samples: ”, len(X_train))
85 print(”Number of testing samples: ”, len(X_test))
86
8z print(”\nTraining sequence statistics”)
ss print(’Minimum length: ”, min(train_lengths))
89 print(”Maximum length: ”, max (train_lengths))
90 print(’Mean length: ”, np. mean(train_lengths))
91 print(’Median length: ”, np. median(train_lengths) )
92
93
94 positive count = np. sum(y_train == 1)
95 negative count = np. sum(y_train == 0)
96
9z print(’Positive revievs:”, positive_count)
98 print(”Negative revievs:”, negative_count)
99
100
101 plt. figure(figsize=(6, 4))
102
403 plt. bar(
404 [”Negative”, ” Positive”) ,
105 [negative_count, positive_count)
106)
102
108 plt. xlabel (” Sentiment”)
109 plt. ylabel(”Number of Revievs”)
110 | plt. title(” IMDb Training Dataset Class Distribution”)
111
112 plt. shov()
113,
114
415 lengths = np. array (train_lengths)
116
17

# ===== PDF PAGE 18 =====
11Z | less_50 = np. sum(lengths i 50)
418 betveen_50_100 = np. sum((lengths 3= 50) 8 (lengths {= 100))
119 betveen_100_200 = np. sum((lengths 3 100) 8 (lengths {= 200))
120 greater_200 = np. sum(lengths 3 200)
121
422 print(”{ 50 vords: ”, less_50)
123 print(”50-100 vords: ”, betveen_50_100)
124 print(” 100-200 vords: ”, betveen_100_200)
125 print(”3 200 vords: ”, greater_200)
126
122
128 plt. figure( figsize=( 8, 5))
129
130 plt. hist( lengths, bins=50)
131
132 plt. xlabel(”Reviev Length” )
133 plt. ylabel(”Number of Revievs”)
134 plt. title(” IMDb Reviev Length Distribution”)
135
136 plt. shov()
132
138
139 X_train_padded = pad_sequences (
140 X_train,
141 max len=MAX_LEN,
142 padding=’ post’ ,
143 truncating=’ post’
144+)
145
146 X_test_padded = pad_sequences (
142 X_test,
148 max len=MAX_LEN,
149 padding=’ post’ ,
150 truncating=’ post’
151)
152
153
154 print(”X_train shape: ”, X_train_padded. shape)
155 print(”X_test shape: ”, X_test_padded. shape)
156
152
158 X_train final, X_val, y_train final, y_val = train_test_split(
159 X_train_padded,
160 y_train,
161 test_size=VALIDATION SIZE,
162 random_state=SEED,
163 stratify=y_train
164)
165
166
46z  print(’Training: ”, X_train_final. shape)
168 print(” Validation: ”, X_val. shape)
169 print(’Testing: ”, X_test_padded. shape)
120
121
122. from tensorflov. keras import Input
123
124 def build rnn(Q) :
125 model = Sequential ([
126 Input (shape=(MAX_LEN, ), | dtype=” int32”) ,
1ZZ
128 Embedding (
129 input_dim=VOCAB_SIZE,
180 output_dim=EMBEDDING_DIM
181 ),
182
183 SimpleRNN (64) ,
184
185 Dense(1, activation=’ sigmoid’ )
186 ))
182
188 model. compile(
189 optimizer=’ adam’ ,
18

# ===== PDF PAGE 19 =====
190 loss=’ binary_crossentropy’ ,

191 metrics=[’ accuracy’ )

192 )

193

194 return model

195

196

192 rnn_model = build_rnn()

198

199 rnn_model. summary ()

200

201

202 def build Istm(Q) :

203 model = Sequential ([

204 Input (shape=(MAX_LEN, ), | dtype=” int32”) ,

205

206 Embedding (

202 input_dim=VOCAB_SIZE,

208 output_dim=EMBEDDING_DIM

209 Yo

210

211 LSTM(64) ,

212

213 Dense(1, activation=’ sigmoid’ )

214 ))

215

216 model. compile(

21Z optimizer=’ adam’ ,

218 loss=’ binary_crossentropy’ ,

219 metrics=[’ accuracy’ )

220 )

221

222 return model

223

224

225 Istm_model = build_lstmQ

226

22% 1stm_model. summary ()

228

229

230 def build bilstmQ :

231 model = Sequential ([

232 Input (shape=(MAX_LEN, ),  dtype=” int32”) ,

233

234 Embedding (

235 input_dim=VOCAB_SIZE,

236 output_dim=EMBEDDING_DIM

232 ),

238

239 Bidirectional (

240 LSTM (64)

241 ),

242

243 Dense(1, activation=’ sigmoid’ )

244 ))

245

246 model. compile(

24z optimizer=’ adam’ ,

248 loss=’ binary_crossentropy’ ,

249 metrics=[’ accuracy’ )

250 )

251

252 return model

253

254

255 bilstm_model = build_bilstmQ

256

25z bilstm_model. summary ()

258

259

260 def build_gru(Q) :

261 model = Sequential ([

262 Input (shape=(MAX_LEN, ),  dtype=” int32”) ,
19

# ===== PDF PAGE 20 =====
263

264 Embedding (

265 input_dim=VOCAB_SIZE,

266 output_dim=EMBEDDING_DIM

262 ),

268

269 GRU (64) ,

220

271 Dense(1, activation=’ sigmoid’ )

222 ))

223

224 model. compile(

225 optimizer=’ adam’ ,

226 loss=’ binary_crossentropy’ ,

222 metrics=[’ accuracy’ )

228 )

229

280 return model

281

282

283 gru_model = build _gru()

284

285 gru_model. summary ()

286

282

288 models = (

289 “RNN”: = build_rnnQ) ,

290 “LSTM”: build_IstmQ ,

291 “Bi-LSTM”: build bilstm(Q ,

292 “GRU”: build_gruQ)

293)

294

295

296 for name, model in models. items() :

29% print(’\n” + “=” * 50)

298 print (name)

299 print (“=" * 50)

300 model. summary ()

301

302

303 print(” Vocabulary size: ”, VOCAB SIZE)

304 print (” Maximum sequence length: ”, MAX_LEN)

305 print(” Embedding dimension: ”, EMBEDDING DIM)

306 print(” Batch size: ”, BATCH_SIZE)

302 print(”Epochs: ”, EPOCHS)

308

309

310 histories = ()

311 training times = ()

312

313. for name, model in models. items() :

314

315 print(”\n” + “=” * 60)

316 print (f” TRAINING (name)”)

31Z print (“=" * 60)

318

319 start_time = time. time()

320

321 history = model. fit (

322 X_train_final,

323 y_train_ final,

324 validation _data=(X_val, y_val) ,

325 epochs=EPOCHS,

326 batch_size=BATCH_SIZE,

322 verbose=1

328 )

329

330 elapsed time = time. time() - start_time

331

332 histories[name) = history

333 training _times[name) = elapsed_time

334

335 print(f”\n(name) training completed. ”)
20

# ===== PDF PAGE 21 =====
336 print(f” Total training time: (elapsed_time:. 2f) seconds” )
332 print(f” Average epoch time: (elapsed_time / EPOCHS:. 2f) seconds” )
338
339
340 for name in models:
341 print (
342 name,
343 “parameters: ”,
344 models[name). count_params ()
345 )
346
34Z
348 for name in models:
349 print (
350 name,
351 “parameters: ”,
352 models[name). count_params ()
353 )
354
355
356 test_probabilities = ()
35z test_predictions = ()
358
359 for name, model in models. items() :
360
361 print (f” Predicting vith (name)... ”)
362
363 probabilities = model. predict (
364 X_test_padded,
365 verbose=0
366 ). ravel ()
36Z
368 predictions = (probabilities 3= 0. 5). astype(int)
369
3Z0 test_probabilities[name) = probabilities
321 test_predictions[name) = predictions
322
323
3Z4 print(’First 10 probabilities: ”)
325 print(test_probabilities[” LSTM”) [: 10) )
326
3zz print(’\nFirst 10 predictions: ”)
328 print (test_predictions[” LSTM’) [: 10) )
329
380 print(”\nActual labels: ”)
381 print (y_test[: 10) )
382
383
384 evaluation_results = [)
385
386 for name in models. keys() :
38Z
388 y_true = y_test
389 y_pred = test_predictions[name)
390
391 accuracy = accuracy_score(y_true, y_pred)
392 precision = precision_score(y_true, y_pred)
393 recall = recall_score(y_true, y_pred)
394 fl = fl_score(y_true, y_pred)
395
396 evaluation_results. append ((
39% ” Model”: name,
398 “Accuracy”: accuracy,
399 ’Precision”: precision,
400 “Recall”: recall,
401 “Fl-Score”: fl
402 ))
403
404 basic_results_df = pd. DataFrame(evaluation_results)
405
406 basic_results_df
40Z
408
21

# ===== PDF PAGE 22 =====
409 specificity_results = [D
410
411. for name in models. keys() :
412
413 y_pred = test_predictions[name)
414
415 cm = confusion_matrix(y_test, y_pred)
416
4aiz tn, fp, fn, tp = cm. ravel()
418
419 specificity = tn / (tn + fp)
420
421 specificity_results. append ((
422 “Model”: name,
423 “Specificity”: specificity
424 ))
425
426 specificity_df = pd. DataFrame(specificity_results)
422
428 specificity_df
429
430
431 basic_results_df = basic_results df. merge(
432 specificity_df,
433 on=" Model”
434)
435
436 basic_results_df
432
438
439 for name in models. keys() :
440
441 cm = confusion_matrix (
442 y_test,
443 test_predictions[name)
444 )
445
446 plt. figure(figsize=(5, 4))
44z
448 sns. heatmap (
449 cm,
450 annot=True,
451 fmt="d",
452 xticklabels=[” Negative”, ” Positive”) ,
453 yticklabels=[” Negative”, ” Positive”)
454 )
455
456 plt. xlabel (” Predicted”)
452 plt. ylabel (” Actual”)
458 plt. title(f” (name) - Confusion Matrix”)
459
460 plt. shov()
461
462
463 advanced_results = [)
464
465 for name in models. keys() :
466
462 y_pred = test_predictions[name)
468 y_prob = test_probabilities[name)
469
4Z0 mcc = matthevs_corrcoef(y_test, y_pred)
4Zi
422 kappa = cohen_kappa_score (
423, y_test,
424 y_pred
425 )
426
AZZ roc_auc = roc_auc_score(
428 y_test,
4z9 y_prob
480 )
481
22

# ===== PDF PAGE 23 =====
482 pr_auc = average_precision_score(
483 y_test,
484 y_prob
485 )
486
48Z advanced_results. append ((
488 “Model”: name,
489 “MCC”: mee,
490 ”“Cohen Kappa”: kappa,
491 ”ROC-AUC”: — roc_auc,
492 ”PR-AUC”: pr_auc
493 ))
494
495 advanced_results_df = pd. DataFrame (
496 advanced_results
492)
498
499 advanced_results df
500
501
502 probability_results = [)
503
504 for name in models. keys() :
505
506 y_prob = test_probabilities[name)
50Z
508 logloss = log_loss(
509 y_test,
510 y_prob
511 )
512
513 brier = brier_score_loss(
514 y_test,
515 y_prob
516 )
512
518 probability_results. append ((
519 “Model”: name,
520 “Log Loss”: logloss,
521 “Brier Score”: brier
522 )
523
524 probability_results_df = pd. DataFrame(
525 probability_results
526)
52Z
528 probability_results df
529
530
531. final_results = (
532 basic_results_df
533 . merge (
534 advanced_results_df,
535 on=" Model”
536 )
53Z . merge (
538 probability_results df,
539 on=" Model”
540 )
541)
542
543 final_results
544
545
546 pd. set_option(
54z ” display. max_columns”,
548 None
549)
550
551 final_results. round (4)
552
553
554. training_results = [)
23

# ===== PDF PAGE 24 =====
555 for name, model in models. items() :
556 total_time = training _times[name)
55Z training_results. append ((
558 “Model”: name,
559 ’Parameters’: model. count_params() ,
560 “Training Time (sec) ”: total_time,
561 “Average Epoch Time (sec) ”: total_time / EPOCHS
562 >)
563
564 training_results_ df = pd. DataFrame(training_results)
565
566 computational_results = training _results_df[
56Z C
568 ’ Model”,
569 ” Parameters”,
520 “Training Time (sec) ”,
521 “Average Epoch Time (sec) ”
522 )
523)
524
525 final_results = final_results. merge(
526 computational _results,
5zz on=" Model”
528)
529
580 final_results. round (4)
581
582
583. final_results. to_csv(
584 ” imdb_rnn_model_comparison. csv”,
585 index=False
586)
58Z
588 print(”Results saved successfully. ”)
589
590
591 best_accuracy_model = final_results. loc[
592 final_results[” Accuracy”). idxmax() ,
593 ” Model”
594)
595
596 best_accuracy = final_results[” Accuracy”) . max()
59Z
598 print(”Best model based on test accuracy: ”)
599 print (best_accuracy_model)
600 print(”Accuracy:”, best_accuracy)
601
602
603 from sklearn. calibration import calibration_curve
604 import matplotlib. pyplot as plt
605
606 plt. figure(figsize=(8,  6))
60Z
608 for name in models. keys() :
609
610 fraction_positive, mean_predicted = calibration_curve(
611 y_test,
612 test_probabilities[name) ,
613 n_bins=10,
614 strategy=" uniform”
615 )
616
61Z plt. plot(
618 mean_predicted,
619 fraction_positive,
620 marker=" 0",
621 label=name
622 )
623
624 plt. plot(
625 (0, D,
626 fo, D,
622 linestyle="——”,
24

# ===== PDF PAGE 25 =====
628 label="Perfect Calibration”
629)
630
631 plt. xlabel (“Mean Predicted Probability”)
632 plt. ylabel(” Fraction of Positives”)
633 plt. title(” Calibration Curves”)
634 plt. legend()
635 plt. grid(True)
636
63Z plt. shov()
638
639
640 vord_index = imdb. get_vord_index()
641
642 reverse_vord_index = (
643 value + 3: key
644 for key, value in vord_index. items ()
645)
646
64Z reverse_vord_index[0) = ” {PAD3”
648 reverse_vord_index[1) = ” iSTART3”
649 reverse_vord_index[2) = ” {UNK3”
650
651
652 def decode_reviev(encoded_reviey) :
653
654 return ” ”. join(
655 reverse_vord_index. get (
656 il,
65z “{UNK3”
658 )
659 for i in encoded_reviev
660 )
661
662
663 chosen_model = “Bi-LSTM”
664
665 y_pred = test_predictions[chosen_model)
666
e6z false_positive_indices = np. vhere(
668 (y_test == 0) 8 (y_pred == 1)
669) [0)
6Z0
6Z1 false_negative_indices = np. vhere(
622 (y_test == 1) 8 (y_pred == 0)
623 ) [0)
624
625 print (
6Z6 ” False Positives: ”,
62Z len(false_positive_indices)
628)
6z9
680 print (
681 ” False Negatives: ”,
682 len(false_negative_indices)
683 )
684
685
686 print (”===== FALSE POSITIVES =====")
68Z
688 for i in false _positive_indices[: 5):
689
690 print(”\nIndex: ”, i)
691 print(” Actual: Negative”)
692 print(” Predicted: Positive”)
693 print (Probability: ”,
694 test_probabilities[chosen_model) [i) )
695
696 print (
69Z “Reviev: ”,
698 decode_reviev(X_test[i) )
699 )
200
25

# ===== PDF PAGE 26 =====
201
202 print (“===== FALSE NEGATIVES =====”)
203
zoa for i in false_negative_indices[: 5):
205
206 print(”\nIndex: ”, i)
202 print (” Actual: Positive”)
208 print (” Predicted: Negative”)
209 print (Probability: ”,
Z10 test_probabilities[chosen_model) [i) )
zn
Z12 print (
213 “Reviev: ”,
214 decode_reviev(X_test[i) )
215 )
216
az
zis final_results. round (4)
z19
220
221 best_index = final_results[” Fl-Score”). idxmax()
222
223 best_model_name = final_results. loc[
224 best_index,
225 Model”
226)
222
228 print(”Best model based on Fl-score: ”)
229 print (best_model_name)
230
231
232 best_model_results = final_results[
233 final_results[” Model”) == best_model_name
234 |)
235
236 =best_model_results. T
232
238
239 ~best_model = models[best_model_name)
240
241 best_model. save(” best_imdb_sentiment_model. keras”)
242
243 print(” Saved model: ”, best_model_name)
244
245
246 import os
24z
248 print (
Z49 “Model file exists: ”,
250 os. path. exists(” best_imdb_sentiment_model. keras”)
21)
252
253
254 loaded_model = tf. keras. models. load_model (
255 ”best_imdb_sentiment_model. keras”
256)
252
258 loaded_model. summary ()
259
260
261 test_probability = loaded_model. predict (
262 X_test_padded[: 5) ,
263 verbose=0
ze). ravel()
265
ze print (test_probability)
26Z
268
269 vord_index = imdb. get_vord_index()
220
221 def encode_nev_reviev(text) :
222
223 vords = text. lover(). splitQ
26

# ===== PDF PAGE 27 =====
224
225 encoded = [)
226
222 for vord in vords:
228
29 index = vord_index. get (vord)
280
281 if index is not None:
282 encoded. append(index + 3)
283 else:
284 encoded. append(2) # fCJNz
285
286 return pad_sequences (
282z [encoded) ,
288 max ]en=MAX_LEN,
289 padding=” post”,
290 truncating=" post”
291 )
292
293
zoa def predict_sentiment (reviev) :
295
296 sequence = encode_nev_reviev(reviev)
29z
298 probability = loaded_model. predict (
299 sequence,
800 verbose=0
801 ) (0) [0)
802
803 if probability 3= 0. 5:
804 sentiment = “Positive”
805 else:
806 sentiment = “Negative”
80zZ
808 return sentiment, probability
809
810
811 reviev = “This movie vas fantastic. I really enjoyed every moment of it. ”
812
813 sentiment, probability = predict_sentiment (reviev)
814
815 print(” Reviev: ”, reviev)
816 print(” Prediction: ”, sentiment)
81Z print(f”Confidence: (probability:. 4f)”)
818
819
820 reviev = “This movie vas boring, disappointing and poorly made. ”
821
822 sentiment, probability = predict_sentiment ( reviev)
823
824 print(”Reviev: ”, reviev)
825 print(” Prediction: ”, sentiment)
826 print(f”Confidence: (probability:. 4f)”)
82z
828
829 !pip install -q gradio
830
831
832 import gradio as gr
833
834
835 def sentiment_app(reviev) :
836
83Z sentiment, probability = predict_sentiment (reviev)
838
839 if sentiment == “Positive”:
840 confidence = probability
841 else:
842 confidence = 1 — probability
843
844 return sentiment, f” (confidence * 100:. 2f)%”
845
846
27

# ===== PDF PAGE 28 =====
84zZ demo = gr. Interface (
848 fn=sentiment_app,
849 inputs=gr. Textbox (
850 lines=6,
851 placeholder="Enter a movie reviev here... ”
852 ),
853 outputs=[
854 gr. Textbox (label=” Sentiment”) ,
855 gr. Textbox (label=” Confidence”)
856 ),
85z title=" IMDb Movie Reviev Sentiment Classifier’,
858 description="Enter a movie reviev to predict vhether it is Positive or Negative. ”
859.)
860
861 demo. launch()
862
863
864 from google. colab import files
865
866 files. dovnload(” best_imdb_sentiment_model. keras”)
B Deployment Screenshots
The following screenshots show the deployed IMDb Movie Review Sentiment Classifier
(Gradio) application running on new reviews.
IMDb Movie Review Sentiment Classifier
99.9%
Clear Submit Flag
Figure 7. A clearly positive review is classified Positive with 99.99% confidence.
IMDb Movie Review Sentiment Classifier
This was terrible move. The story was boring and te acting was disappointing Negative
100.00%
Clear Submit Goe)
Figure 8. A clearly negative review is classified Negative with 100.00% confidence.
28
