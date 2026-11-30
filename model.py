"""LSTM + Multi-Head Self-Attention model architecture and custom F1Score metric."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.regularizers import l2

from config import NUM_CLASSES, NUM_FEATURES, WINDOW_SIZE


class F1Score(keras.metrics.Metric):
    """Custom F1 metric used during training and model serialization."""

    def __init__(self, name="f1_score", average="weighted", **kwargs):
        super().__init__(name=name, **kwargs)
        self.average = average
        self.f1 = self.add_weight(name="f1", initializer="zeros")
        self.precision_fn = keras.metrics.Precision()
        self.recall_fn = keras.metrics.Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred_classes = tf.argmax(y_pred, axis=1)
        y_true_classes = tf.argmax(y_true, axis=1)
        self.precision_fn.update_state(
            y_true_classes, y_pred_classes, sample_weight=sample_weight
        )
        self.recall_fn.update_state(
            y_true_classes, y_pred_classes, sample_weight=sample_weight
        )

    def result(self):
        precision = self.precision_fn.result()
        recall = self.recall_fn.result()
        return 2 * (precision * recall) / (
            precision + recall + keras.backend.epsilon()
        )

    def reset_state(self):
        self.precision_fn.reset_state()
        self.recall_fn.reset_state()
        self.f1.assign(0)

    def get_config(self):
        base_config = super().get_config()
        return {**base_config, "average": self.average}


def build_lstm_attention_model(
    window_size=WINDOW_SIZE,
    num_features=NUM_FEATURES,
    num_classes=NUM_CLASSES,
    lstm1_units=256,
    lstm2_units=32,
    num_heads=4,
    attention_key_dim=64,
    ffn_inner_units=2048,
    dropout_rate=0.2,
    l2_reg_lstm1=0.0036,
    l2_reg_lstm2=0.001,
    learning_rate=0.0002,
):
    """Build and compile the LSTM + Multi-Head Attention gesture recognition network (Fig. 1)."""
    masking_layer = layers.Masking(mask_value=-1)
    inputs = tf.keras.Input(shape=(window_size, num_features))

    # First LSTM + Masking + Dropout
    lstm1 = layers.LSTM(
        lstm1_units, return_sequences=True, kernel_regularizer=l2(l2=l2_reg_lstm1)
    )(inputs)
    masked_lstm1 = masking_layer(lstm1)
    dropout1 = layers.Dropout(dropout_rate)(masked_lstm1)

    # Multi-Head Self-Attention + Feed-Forward Network
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=attention_key_dim
    )(dropout1, dropout1)
    ffn_inner = layers.Dense(units=ffn_inner_units, activation="relu")(attention_output)
    ffn_output = layers.Dense(units=lstm1_units)(ffn_inner)

    # Residual connection + Layer Normalization
    if dropout1.shape[-1] == ffn_output.shape[-1]:
        concatenated = layers.LayerNormalization()(dropout1 + ffn_output)
    else:
        print(
            "Warning: LSTM/Dropout output shape doesn't match FFN output shape "
            "for residual connection."
        )
        concatenated = layers.Concatenate(axis=2)([dropout1, ffn_output])

    # Second LSTM + Dropout + Softmax classification head
    lstm2 = layers.LSTM(
        lstm2_units, return_sequences=False, kernel_regularizer=l2(l2=l2_reg_lstm2)
    )(concatenated)
    dropout2 = layers.Dropout(dropout_rate)(lstm2)
    outputs = layers.Dense(num_classes, activation="softmax")(dropout2)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=AdamW(learning_rate),
        metrics=["accuracy", F1Score(average="weighted")],
    )
    return model


def create_and_train_lstm_attention_model(
    X_train,
    y_train,
    X_val,
    y_val,
    class_weights,
    window_size=WINDOW_SIZE,
    num_features=NUM_FEATURES,
    num_classes=NUM_CLASSES,
    epochs=40,
    batch_size=32,
    lstm1_units=256,
    lstm2_units=32,
    num_heads=4,
    attention_key_dim=64,
    ffn_inner_units=2048,
    dropout_rate=0.2,
    l2_reg_lstm1=0.0036,
    l2_reg_lstm2=0.001,
    learning_rate=0.0002,
    patience=10,
    verbose_es=1,
):
    """Create, compile, and train the LSTM + Multi-Head Attention model."""
    model = build_lstm_attention_model(
        window_size=window_size,
        num_features=num_features,
        num_classes=num_classes,
        lstm1_units=lstm1_units,
        lstm2_units=lstm2_units,
        num_heads=num_heads,
        attention_key_dim=attention_key_dim,
        ffn_inner_units=ffn_inner_units,
        dropout_rate=dropout_rate,
        l2_reg_lstm1=l2_reg_lstm1,
        l2_reg_lstm2=l2_reg_lstm2,
        learning_rate=learning_rate,
    )

    stop_early = EarlyStopping(
        monitor="val_loss",
        verbose=verbose_es,
        patience=patience,
        restore_best_weights=True,
    )

    print("Training the model...")
    gpus = tf.config.list_physical_devices("GPU")
    device_name = "/GPU:0" if gpus else "/CPU:0"
    with tf.device(device_name):
        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            class_weight=class_weights,
            batch_size=batch_size,
            callbacks=[stop_early],
        )

    print("Training finished.")
    return model


def load_saved_model(model_path):
    """Load a saved .keras model with the custom F1Score metric registered."""
    return keras.models.load_model(model_path, custom_objects={"F1Score": F1Score})
