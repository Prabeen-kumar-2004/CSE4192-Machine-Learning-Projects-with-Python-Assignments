import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from feature_engineering import NUMERIC_FEATURES, CATEGORICAL_FEATURES

EMBEDDING_DIMS = {
    "pickup_hour": 9, "pickup_dow": 5, "pickup_month": 7,
    "year_idx": 5, "pickup_cluster": 9, "dropoff_cluster": 9
}

def regression_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }

def train_lightgbm(X_train, y_train, X_valid, y_valid):
    model = LGBMRegressor(
        n_estimators=4000, learning_rate=0.03, num_leaves=255,
        min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=1.0, objective="regression",
        random_state=42, n_jobs=-1
    )
    model.fit(
        X_train, np.log1p(y_train),
        categorical_feature=CATEGORICAL_FEATURES,
        eval_set=[(X_valid, np.log1p(y_valid))],
        eval_metric="rmse",
        callbacks=[early_stopping(100), log_evaluation(100)]
    )
    return model

def _build_dnn(numeric_dim, cardinalities):
    import tensorflow as tf
    inputs, embeddings = {}, []
    for col in CATEGORICAL_FEATURES:
        inp = tf.keras.Input(shape=(1,), name=col, dtype="int32")
        inputs[col] = inp
        vocab_size = max(2, int(cardinalities[col]) + 1)
        emb = tf.keras.layers.Embedding(vocab_size, EMBEDDING_DIMS[col], name=f"{col}_embedding")(inp)
        embeddings.append(tf.keras.layers.Flatten()(emb))
    numeric_input = tf.keras.Input(shape=(numeric_dim,), name="numeric_features")
    inputs["numeric_features"] = numeric_input
    x = tf.keras.layers.Concatenate()(embeddings + [numeric_input])
    for units, rate in [(256, 0.25), (128, 0.25), (64, 0.125)]:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(rate)(x)
    output = tf.keras.layers.Dense(1, activation="linear")(x)
    model = tf.keras.Model(inputs=inputs, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.Huber(delta=1.0),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae"),
                 tf.keras.metrics.RootMeanSquaredError(name="rmse")]
    )
    return model

def _dnn_inputs(frame, scaler, fit=False):
    import pandas as pd
    numeric = frame[NUMERIC_FEATURES].astype("float32")
    numeric_values = scaler.fit_transform(numeric) if fit else scaler.transform(numeric)
    values = {"numeric_features": numeric_values.astype("float32")}
    for col in CATEGORICAL_FEATURES:
        values[col] = frame[col].astype("int32").to_numpy().reshape(-1, 1)
    return values

def train_dnn(X_train, y_train, X_valid, y_valid):
    import tensorflow as tf
    scaler = StandardScaler()
    train_inputs = _dnn_inputs(X_train, scaler, fit=True)
    valid_inputs = _dnn_inputs(X_valid, scaler, fit=False)
    cardinalities = {c: int(max(X_train[c].max(), X_valid[c].max())) for c in CATEGORICAL_FEATURES}
    model = _build_dnn(len(NUMERIC_FEATURES), cardinalities)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
    ]
    model.fit(
        train_inputs, np.log1p(y_train), validation_data=(valid_inputs, np.log1p(y_valid)),
        epochs=40, batch_size=1024, callbacks=callbacks, verbose=1
    )
    return model, scaler, cardinalities

def dnn_predict(model, scaler, frame):
    inputs = _dnn_inputs(frame, scaler, fit=False)
    return np.expm1(model.predict(inputs, verbose=0).reshape(-1)).clip(min=0)
