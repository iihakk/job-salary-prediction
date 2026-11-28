"""Job title -> 384 numbers with the pretrained sentence model all-MiniLM-L6-v2 (not trained by us).

The vectors of the titles in the training data are cached in data/title_embeddings.npz; any other text is embedded
when it first appears and then remembered, so a typed title costs one model call (about 5 ms).
"""
import threading

import numpy as np

from .features import DATA, clean_title

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, preload=False):
        z = np.load(DATA / "title_embeddings.npz", allow_pickle=True)
        self.cache = {str(t): v for t, v in zip(z["titles"], z["vectors"])}
        self._model, self._lock = None, threading.Lock()
        if preload:
            self.model()

    def model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                try:                                   # the model is normally already on disk
                    self._model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
                except Exception:
                    self._model = SentenceTransformer(MODEL_NAME, device="cpu")
            return self._model

    def vectors(self, titles):
        titles = [clean_title(t) for t in titles]
        new = sorted({t for t in titles if t not in self.cache})
        if new:
            m = self.model()
            with self._lock:
                vec = m.encode(new, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            for t, v in zip(new, vec):
                self.cache[t] = np.asarray(v, dtype=np.float32)
        return np.vstack([self.cache[t] for t in titles]).astype(np.float32)

    def vector(self, title):
        return self.vectors([title])[0]
