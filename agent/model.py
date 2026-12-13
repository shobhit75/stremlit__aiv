"""Intent classifier: word + character TF-IDF features into a Keras network."""
import json

import joblib
import numpy as np
import keras
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from . import config


def build_vectorizer():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                 max_features=16000, sublinear_tf=True)),
    ])


class Batches(keras.utils.PyDataset):
    """Densify sparse features one batch at a time to keep memory low."""

    def __init__(self, x, y=None, size=64, shuffle=False):
        super().__init__()
        self.x, self.y, self.size, self.shuffle = x, y, size, shuffle
        self.rng = np.random.default_rng(config.SEED)
        self.order = np.arange(x.shape[0])
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.order) / self.size))

    def __getitem__(self, i):
        idx = self.order[i * self.size:(i + 1) * self.size]
        x = self.x[idx].toarray().astype("float32")
        return x if self.y is None else (x, self.y[idx])

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def build_network(n_features, n_classes):
    net = keras.Sequential([
        keras.layers.Input((n_features,)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(n_classes),  # logits
    ])
    net.compile(optimizer=keras.optimizers.Adam(1e-3),
                loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                metrics=["accuracy"])
    return net


def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


class IntentModel:
    def __init__(self, vectorizer, network, meta):
        self.vectorizer, self.network, self.meta = vectorizer, network, meta
        self.labels = meta["labels"]

    def logits(self, texts):
        x = self.vectorizer.transform(texts)
        return np.vstack([self.network(Batches(x)[i], training=False).numpy()
                          for i in range(len(Batches(x)))])

    def probabilities(self, texts):
        return softmax(self.logits(texts), self.meta["temperature"])

    def predict(self, text, k=3):
        p = self.probabilities([text])[0]
        return [(self.labels[i], float(p[i])) for i in np.argsort(p)[::-1][:k]]

    def save(self, path):
        path.mkdir(parents=True)
        joblib.dump(self.vectorizer, path / "vectorizer.joblib")
        self.network.save(path / "network.keras")
        (path / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, path=None):
        """Load the promoted model. Only load artifacts you built: joblib can run code."""
        if path is None:
            pointer = config.MODEL_DIR / "current.txt"
            if not pointer.exists():
                raise FileNotFoundError("No model yet. Run: python -m agent.train")
            path = config.MODEL_DIR / pointer.read_text().strip()
        meta = json.loads((path / "meta.json").read_text())
        return cls(joblib.load(path / "vectorizer.joblib"),
                   keras.models.load_model(path / "network.keras"), meta)
