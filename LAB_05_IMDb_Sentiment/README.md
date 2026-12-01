# LAB 05 — IMDb Sentiment Classification Using RNNs

Refactored reconstruction of the supplied report's notebook appendix (pages 16–28). Compares Simple RNN, LSTM, Bi-LSTM and GRU using the Keras IMDb dataset, vocabulary 10,000, sequence length 100, embedding size 128, 64 recurrent units, batch size 64 and 10 epochs. Includes EDA, evaluation metrics, plots, Bi-LSTM error analysis and a Gradio interface.

## Run
Use Python 3.10 or 3.11 in a virtual environment.

```bash
pip install -r requirements.txt
python main.py
python app.py
```

The IMDb dataset and vocabulary download automatically on first use. Training saves the selected model in `best_imdb_sentiment_model.keras` and plots and comparison CSV in `results/`. For a shorter trial use `python main.py --epochs 1`.

## Differences and limitations
The notebook listing was reorganized, duplicated statements removed, and plots saved instead of displayed. Encoding adds the Keras start token and maps out-of-vocabulary IDs to UNK to prevent invalid embedding indices. Model selection uses validation F1 rather than test F1 to avoid selection leakage. The original report selected GRU and reported 78.17% test accuracy; this reconstruction has not reproduced those results. The report's proposed sensitivity experiments were not run quantitatively and are not included. Dataset and trained weights are not bundled. Python syntax checked; end-to-end training and app execution not verified.
