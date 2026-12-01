from functools import lru_cache
from pathlib import Path
import gradio as gr
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from data_preprocessing import encode_review


@lru_cache(maxsize=1)
def resources():
    path = Path(__file__).resolve().parent / 'best_imdb_sentiment_model.keras'
    if not path.exists():
        raise gr.Error('Train the model first using python main.py.')
    return load_model(path), imdb.get_word_index()


def predict_sentiment(review):
    if not review.strip():
        raise gr.Error('Enter a movie review.')
    model, index = resources()
    p = float(model.predict(encode_review(review, index), verbose=0)[0, 0])
    return ('Positive' if p >= .5 else 'Negative', f'{100 * max(p, 1-p):.2f}%')


if __name__ == '__main__':
    gr.Interface(fn=predict_sentiment, inputs=gr.Textbox(lines=5, label='Movie review'),
                 outputs=[gr.Textbox(label='Sentiment'), gr.Textbox(label='Confidence')],
                 title='IMDb Movie Review Sentiment Classifier',
                 description='Educational model; confidence may be poorly calibrated.').launch()
