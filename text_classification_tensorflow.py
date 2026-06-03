import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_datasets as tfds
import os

# Suppress TensorFlow warnings for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Load IMDB reviews dataset
train_data, validation_data, test_data = tfds.load(
    name="imdb_reviews",
    split=('train[:60%]', 'train[60%:]', 'test'),
    as_supervised=True
)

# Preview training examples
train_example_batch, train_labels_batch = next(iter(train_data.batch(10)))

print("Sample training texts:")
print(train_example_batch[:3])
print("\nSample training labels:")
print(train_labels_batch[:3])

# TensorFlow Hub embedding layer
embedding = "https://tfhub.dev/google/tf2-preview/gnews-swivel-20dim/1"

hub_layer = hub.KerasLayer(
    embedding,
    input_shape=[],
    dtype=tf.string,
    trainable=True
)

# Test embedding output
print("\nEmbedding output shape:")
print(hub_layer(train_example_batch[:3]).shape)

# Build model using subclassing API (more compatible with tf-hub)
class TextClassificationModel(tf.keras.Model):
    def __init__(self, hub_layer):
        super(TextClassificationModel, self).__init__()
        self.hub_layer = hub_layer
        self.dense1 = tf.keras.layers.Dense(16, activation='relu')
        self.dense2 = tf.keras.layers.Dense(1)
    
    def call(self, x, training=None):
        x = self.hub_layer(x)
        x = self.dense1(x)
        return self.dense2(x)

model = TextClassificationModel(hub_layer)

# Compile model
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Build the model
print("\nBuilding model...")
model.build(input_shape=(None,))

print("\nModel Architecture:")
model.summary()

# Train model
print("\nTraining model...")
history = model.fit(
    train_data.shuffle(10000).batch(100),
    epochs=25,
    validation_data=validation_data.batch(100),
    verbose=1
)

# Evaluate model
print("\nEvaluating model...")
results = model.evaluate(test_data.batch(100), verbose=2)

# Print results
print("\nFinal Results:")
for name, value in zip(model.metrics_names, results):
    print("%s: %.3f" % (name, value))
