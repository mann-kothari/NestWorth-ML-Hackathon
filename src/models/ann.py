
"""
NestWorth Deep Learning Models

Artificial Neural Networks for regression
and binary classification.
"""

import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_ann(
    input_dim,
    task="regression",
    hidden_units=(64, 32),
    dropout_rate=0.0,
    learning_rate=0.001,
    l2_strength=0.0,
    batch_norm=False,
    seed=42
):
    """Build a configurable neural network."""

    if task not in ("regression", "classification"):
        raise ValueError("Unknown task")

    keras.utils.set_random_seed(seed)

    model = keras.Sequential(
        name=f"ann_{task}"
    )

    model.add(
        keras.Input(shape=(input_dim,))
    )

    for units in hidden_units:

        model.add(
            layers.Dense(
                units,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizers.l2(
                    l2_strength
                )
            )
        )

        if batch_norm:
            model.add(layers.BatchNormalization())

        model.add(layers.Activation("relu"))

        if dropout_rate > 0:
            model.add(
                layers.Dropout(dropout_rate)
            )

    if task == "regression":

        model.add(
            layers.Dense(1, activation="linear")
        )

        loss = "mse"

        metrics = [
            keras.metrics.MeanAbsoluteError(
                name="mae"
            ),
            keras.metrics.RootMeanSquaredError(
                name="rmse"
            )
        ]

    else:

        model.add(
            layers.Dense(1, activation="sigmoid")
        )

        loss = "binary_crossentropy"

        metrics = [
            keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),
            keras.metrics.AUC(name="auc")
        ]

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss=loss,
        metrics=metrics
    )

    return model


def build_baseline_ann(
    input_dim,
    task="regression"
):
    return build_ann(
        input_dim=input_dim,
        task=task,
        hidden_units=(64, 32)
    )


def build_deep_ann(
    input_dim,
    task="regression"
):
    return build_ann(
        input_dim=input_dim,
        task=task,
        hidden_units=(128, 64, 32)
    )


def build_regularized_ann(
    input_dim,
    task="regression"
):
    return build_ann(
        input_dim=input_dim,
        task=task,
        hidden_units=(128, 64, 32),
        dropout_rate=0.2,
        l2_strength=0.0001,
        batch_norm=True
    )


def get_ann_models(
    input_dim,
    task="regression"
):
    """Return fresh ANN model instances."""

    return {
        "ANN_Baseline": build_baseline_ann(
            input_dim, task
        ),

        "ANN_Deep": build_deep_ann(
            input_dim, task
        ),

        "ANN_Regularized": build_regularized_ann(
            input_dim, task
        )
    }


def get_callbacks(task="regression", patience=15):

    if task == "regression":
        monitor = "val_loss"
        mode = "min"

    elif task == "classification":
        monitor = "val_auc"
        mode = "max"

    else:
        raise ValueError("Unknown task")

    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=patience,
            restore_best_weights=True
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode=mode,
            factor=0.5,
            patience=5,
            min_lr=1e-6
        ),

        keras.callbacks.TerminateOnNaN()
    ]
