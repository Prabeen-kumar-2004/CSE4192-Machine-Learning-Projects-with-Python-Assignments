from tensorflow.keras import Input, Sequential, layers
from data_preprocessing import VOCAB_SIZE, MAX_LEN, EMBEDDING_DIM


def build_model(name):
    recurrent = {'RNN': lambda: layers.SimpleRNN(64),
                 'LSTM': lambda: layers.LSTM(64),
                 'Bi-LSTM': lambda: layers.Bidirectional(layers.LSTM(64)),
                 'GRU': lambda: layers.GRU(64)}
    model = Sequential([Input(shape=(MAX_LEN,), dtype='int32'),
                        layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM),
                        recurrent[name](), layers.Dense(1, activation='sigmoid')])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
