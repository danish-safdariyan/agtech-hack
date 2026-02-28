import tensorflow as tf

model = tf.keras.models.load_model("pest_classifier.keras")

# Example inference
import numpy as np

embedding = np.random.rand(1, 1024).astype("float32")  # real embedding goes here
prob = model.predict(embedding)[0, 0]

print("Pest probability:", prob)
