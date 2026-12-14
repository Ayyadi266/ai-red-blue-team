"""Second-framework mini-example — TensorFlow / Keras (section 7.7).

Owner: Red Team (Mohammed Ayyadi, Soufian Lahfia).

The main MLP is implemented in PyTorch (Module C, Blue Team). To cover the second
framework without maintaining two full systems, this is a small, self-contained
Keras classifier trained on the same prepared lab data. Purpose is pedagogical:
show the second environment and give a like-for-like comparison point.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # quiet TF startup logs

import numpy as np

from .common import REPORTS_DIR, ensure_dirs, get_logger
from .metrics import classification_metrics

log = get_logger("tf_mini")


def run(ds, config) -> dict:
    import tensorflow as tf

    tf.random.set_seed(config["seed"])
    tf.get_logger().setLevel("ERROR")

    n_features = ds.X_train.shape[1]
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])

    model.fit(
        ds.X_train, ds.y_train,
        validation_data=(ds.X_val, ds.y_val),
        epochs=15, batch_size=config["detection"]["mlp"]["batch_size"],
        class_weight=ds.class_weight, verbose=0,
    )

    proba = model.predict(ds.X_test, verbose=0).ravel()
    pred = (proba >= 0.5).astype(int)
    met = classification_metrics(ds.y_test, pred) | {"model": "MLP (TensorFlow/Keras)"}

    result = {"tensorflow_mini_mlp": met,
              "note": "Second-framework mini-example; main MLP is PyTorch (Module C)."}
    (REPORTS_DIR / "second_framework_tf_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    log.info("Keras MLP: precision=%.3f recall=%.3f f1=%.3f",
             met["precision"], met["recall"], met["f1"])
    return result


def main():
    from .common import load_config, set_seed
    from .module_b_data import prepare
    cfg = load_config()
    set_seed(cfg["seed"])
    ds = prepare(cfg)
    run(ds, cfg)


if __name__ == "__main__":
    main()
