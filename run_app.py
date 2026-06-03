import os
import webbrowser
from threading import Timer
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_datasets as tfds
import tf_keras as keras
import numpy as np

# Set environment variable to use legacy Keras for compatibility with TF Hub
os.environ['TF_USE_LEGACY_KERAS'] = '1'

app = Flask(__name__)

# Constants
MODEL_PATH = 'imdb_text_classifier.h5'
PORT = 5000

# Global model variable
model = None

def train_model():
    """Trains the model if the .h5 file is missing."""
    print("Model file not found. Starting training process (this may take a few minutes)...")
    
    # Load dataset
    train_data, validation_data, test_data = tfds.load(
        name="imdb_reviews",
        split=('train[:60%]', 'train[60%:]', 'test'),
        as_supervised=True
    )

    # Build model
    embedding = "https://tfhub.dev/google/tf2-preview/gnews-swivel-20dim/1"
    hub_layer = hub.KerasLayer(embedding, input_shape=[], dtype=tf.string, trainable=True)

    m = keras.Sequential([
        hub_layer,
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1)
    ])

    m.compile(optimizer='adam',
              loss=keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=['accuracy'])

    # Train
    m.fit(train_data.shuffle(10000).batch(512),
          epochs=10, # Reduced epochs for faster initial setup
          validation_data=validation_data.batch(512),
          verbose=1)

    # Save
    print(f"Saving trained model to {MODEL_PATH}...")
    m.save(MODEL_PATH)
    return m

def load_or_train_model():
    global model
    if os.path.exists(MODEL_PATH):
        print("Loading existing model...")
        model = keras.models.load_model(MODEL_PATH, custom_objects={'KerasLayer': hub.KerasLayer})
    else:
        model = train_model()
    print("Model ready for analysis.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not initialized'}), 500
    
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    
    text = data['text']
    # Perform prediction
    predictions = model.predict([text])
    probability = float(tf.nn.sigmoid(predictions[0][0]).numpy())
    
    sentiment = "Positive" if probability > 0.5 else "Negative"
    confidence = probability if sentiment == "Positive" else (1 - probability)
    
    return jsonify({
        'text': text,
        'sentiment': sentiment,
        'confidence': round(confidence * 100, 2)
    })

def open_browser():
    """Opens the local browser to the app URL."""
    webbrowser.open_new(f"http://127.0.0.1:{PORT}")

if __name__ == '__main__':
    # Initialize model (Load or Train)
    load_or_train_model()
    
    # Automatically open the browser after a short delay
    Timer(1.5, open_browser).start()
    
    # Start Flask server
    print(f"Starting server on http://127.0.0.1:{PORT}")
    app.run(debug=False, port=PORT)
