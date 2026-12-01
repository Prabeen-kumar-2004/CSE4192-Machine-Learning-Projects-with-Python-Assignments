import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import imdb
from tensorflow.keras.utils import pad_sequences

SEED = 42
VOCAB_SIZE = 10000
MAX_LEN = 100
EMBEDDING_DIM = 128
BATCH_SIZE = 64
EPOCHS = 10


def pad(reviews):
    return pad_sequences(reviews, maxlen=MAX_LEN, padding='post', truncating='post')


def load_data():
    (train, labels), (test, test_labels) = imdb.load_data(num_words=VOCAB_SIZE)
    x_train, x_val, y_train, y_val = train_test_split(
        pad(train), labels, test_size=.2, random_state=SEED, stratify=labels)
    return x_train, x_val, y_train, y_val, pad(test), test_labels, train, labels, test


def encode_review(text, word_index):
    # Match Keras IMDb reserved tokens and vocabulary limit.
    encoded = [1]
    for word in text.lower().split():
        index = word_index.get(word)
        encoded.append(index + 3 if index is not None and index + 3 < VOCAB_SIZE else 2)
    return pad([encoded])


def decode_review(sequence, word_index):
    reverse = {v + 3: k for k, v in word_index.items()}
    reverse.update({0: '<PAD>', 1: '<START>', 2: '<UNK>'})
    return ' '.join(reverse.get(i, '<UNK>') for i in sequence)
