"""Train, calibrate and (only if it passes the gate) promote a new model.

    python -m agent.train
"""
import json
from datetime import datetime, timezone

import keras
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import config, data, store
from .model import Batches, IntentModel, build_network, build_vectorizer, softmax


def fit_temperature(logits, y):
    def nll(t):
        return -np.log(softmax(logits, t)[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def pick_threshold(probs, y, target):
    """Lowest confidence threshold at which accepted predictions reach the target."""
    conf, correct = probs.max(1), probs.argmax(1) == y
    for t in np.linspace(0.05, 0.99, 95):
        accepted = conf >= t
        if accepted.any() and correct[accepted].mean() >= target:
            return round(float(t), 2)
    return 0.99


def passes_gate(val_accuracy, current_accuracy):
    if val_accuracy < config.MIN_VAL_ACCURACY:
        return False
    return current_accuracy is None or val_accuracy >= current_accuracy - config.MAX_REGRESSION


def current_accuracy():
    pointer = config.MODEL_DIR / "current.txt"
    if not pointer.exists():
        return None
    meta = config.MODEL_DIR / pointer.read_text().strip() / "meta.json"
    return json.loads(meta.read_text())["val_accuracy"]


def main(epochs=30):
    keras.utils.set_random_seed(config.SEED)
    train, val, _ = data.load_splits()
    labels = sorted(train.category.unique())
    index = {name: i for i, name in enumerate(labels)}

    # Human corrections go into training only, so validation stays comparable
    fixes = [(t, c) for t, c in store.corrections() if c in index]
    if fixes:
        train = pd.concat([train, pd.DataFrame(fixes, columns=["text", "category"])])

    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(train.text)
    x_val = vectorizer.transform(val.text)
    y_train = train.category.map(index).to_numpy()
    y_val = val.category.map(index).to_numpy()

    net = build_network(x_train.shape[1], len(labels))
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True)
    history = net.fit(Batches(x_train, y_train, shuffle=True),
                      validation_data=Batches(x_val, y_val),
                      epochs=epochs, callbacks=[stop], verbose=2)

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    model = IntentModel(vectorizer, net, {"labels": labels, "temperature": 1.0})
    logits = model.logits(val.text)
    model.meta["temperature"] = fit_temperature(logits, y_val)
    probs = softmax(logits, model.meta["temperature"])
    model.meta.update(
        version=version,
        threshold=pick_threshold(probs, y_val, config.TARGET_ACCEPTED_ACCURACY),
        val_accuracy=float((probs.argmax(1) == y_val).mean()),
        train_rows=len(train), corrections_used=len(fixes),
        history={k: [float(v) for v in vs] for k, vs in history.history.items()},
    )
    model.save(config.MODEL_DIR / version)

    previous = current_accuracy()
    if not passes_gate(model.meta["val_accuracy"], previous):
        raise SystemExit(f"NOT promoted: val accuracy {model.meta['val_accuracy']:.4f}, "
                         f"current {previous}")
    tmp = config.MODEL_DIR / "current.tmp"
    tmp.write_text(version)
    tmp.replace(config.MODEL_DIR / "current.txt")
    print(f"Promoted {version}: val accuracy {model.meta['val_accuracy']:.4f}, "
          f"threshold {model.meta['threshold']}")


if __name__ == "__main__":
    main()
