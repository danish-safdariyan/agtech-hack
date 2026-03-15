"""
Acoustic pest classifier inference — model trained in Kaggle.
Smart Acoustic Pest Detection: voice/audio → 1024-d audio features → pest probability.
Model expects 1024-d vectors from signal processing (mel spectrogram / MFCC pipeline).
"""

import os
import numpy as np
import tensorflow as tf

# Path to the Keras model (trained in Kaggle)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pest_classifier.keras")


def load_model(path=MODEL_PATH):
    """Load the pest classifier model."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return tf.keras.models.load_model(path)


def predict_from_embedding(model, embedding: np.ndarray) -> float:
    """
    Get pest probability from a single 1024-d audio feature vector.

    Args:
        model: Loaded pest classifier model.
        embedding: Audio features from mel spectrogram/MFCC pipeline; shape (1024,) or (1, 1024), dtype float32.

    Returns:
        Pest probability in [0, 1].
    """
    if embedding.ndim == 1:
        embedding = np.expand_dims(embedding, axis=0)
    if embedding.shape[-1] != 1024:
        raise ValueError(f"Expected embedding size 1024, got {embedding.shape[-1]}")
    embedding = np.asarray(embedding, dtype="float32")
    prob = model.predict(embedding, verbose=0)
    return float(prob[0, 0])


def predict_batch(model, embeddings: np.ndarray) -> np.ndarray:
    """
    Get pest probabilities for a batch of embeddings.

    Args:
        model: Loaded pest classifier model.
        embeddings: Shape (N, 1024), dtype float32.

    Returns:
        Array of shape (N,) with pest probabilities.
    """
    if embeddings.shape[-1] != 1024:
        raise ValueError(f"Expected embedding size 1024, got {embeddings.shape[-1]}")
    embeddings = np.asarray(embeddings, dtype="float32")
    probs = model.predict(embeddings, verbose=0)
    return probs[:, 0]


if __name__ == "__main__":
    model = load_model()

    # Example 1: single random feature vector (use predict_from_audio.py for real audio)
    embedding = np.random.rand(1, 1024).astype("float32")
    prob = predict_from_embedding(model, embedding)
    print("Pest probability (random features):", round(prob, 4))

    # Example 2: batch
    batch = np.random.rand(3, 1024).astype("float32")
    probs = predict_batch(model, batch)
    print("Batch probabilities:", [round(p, 4) for p in probs])
