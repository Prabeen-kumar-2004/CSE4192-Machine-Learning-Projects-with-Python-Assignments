def build_residual_mlp(input_dim, dropout=0.25):
    """Build the report-inspired residual MLP. Requires TensorFlow."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is optional; install it with `pip install tensorflow`.") from exc

    inputs = tf.keras.Input(shape=(input_dim,), name="clinical_features")
    x = tf.keras.layers.Dense(64, activation="swish")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    residual = tf.keras.layers.Dense(64, activation=None)(x)
    y = tf.keras.layers.Dense(64, activation="swish")(x)
    y = tf.keras.layers.Dropout(dropout)(y)
    x = tf.keras.layers.Add()([y, residual])
    x = tf.keras.layers.Activation("swish")(x)
    x = tf.keras.layers.Dense(32, activation="swish")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="clinical_residual_mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc"), tf.keras.metrics.Recall(name="recall")]
    )
    return model
