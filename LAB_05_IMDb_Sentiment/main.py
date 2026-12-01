import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from data_preprocessing import load_data, decode_review, SEED, EPOCHS, BATCH_SIZE
from models import build_model
from evaluation import evaluate, plot_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    tf.keras.utils.set_random_seed(SEED)
    out = Path('results'); out.mkdir(exist_ok=True)
    x, val, y, yval, test, yt, raw_train, labels, raw_test = load_data()
    lengths = np.array([len(r) for r in raw_train])
    print('Review lengths:', lengths.min(), lengths.max(), lengths.mean(), np.median(lengths))
    print('Length buckets:', (lengths < 50).sum(), ((lengths >= 50)&(lengths <= 100)).sum(),
          ((lengths > 100)&(lengths <= 200)).sum(), (lengths > 200).sum())
    fig, ax = plt.subplots(); ax.bar(['Negative', 'Positive'], np.bincount(labels)); fig.savefig(out/'class_distribution.png'); plt.close(fig)
    fig, ax = plt.subplots(); ax.hist(lengths, bins=50); ax.set(xlabel='Review length'); fig.savefig(out/'review_lengths.png'); plt.close(fig)
    models, histories, probabilities, rows = {}, {}, {}, []
    for name in ('RNN', 'LSTM', 'Bi-LSTM', 'GRU'):
        model = build_model(name); model.summary()
        start = time.perf_counter()
        history = model.fit(x, y, validation_data=(val, yval), epochs=args.epochs, batch_size=BATCH_SIZE)
        duration = time.perf_counter() - start
        p = model.predict(test, verbose=0).ravel()
        models[name], histories[name], probabilities[name] = model, history.history, p
        rows.append({'Model': name, **evaluate(yt, p), 'Parameters': model.count_params(),
                     'Training Time (sec)': duration, 'Average Epoch Time (sec)': duration/args.epochs})
    results = pd.DataFrame(rows)
    results.to_csv(out/'imdb_rnn_model_comparison.csv', index=False)
    print(results.to_string(index=False))
    plot_results(yt, probabilities, histories, out)
    p = probabilities['Bi-LSTM']; pred = p >= .5
    index = imdb.get_word_index()
    for label, mask in [('False positives', (yt == 0)&pred), ('False negatives', (yt == 1)&~pred)]:
        print(label, int(mask.sum()))
        for i in np.flatnonzero(mask)[:5]:
            print(i, float(p[i]), decode_review(raw_test[i], index))
    # Use validation F1 for selection, rather than selecting on the held-out test set.
    from sklearn.metrics import f1_score
    best = max(models, key=lambda n: f1_score(yval, models[n].predict(val, verbose=0).ravel() >= .5, zero_division=0))
    models[best].save('best_imdb_sentiment_model.keras')
    print('Saved validation-selected model:', best)


if __name__ == '__main__':
    main()
