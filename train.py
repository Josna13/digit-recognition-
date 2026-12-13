import os
# Suppress TensorFlow logging to avoid cluttering output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import numpy as np

def main():
    print("Loading MNIST dataset...")
    # Load MNIST dataset
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print(f"Original training data shape: {x_train.shape}")

    # Preprocess the data
    # Reshape to include channel dimension (1 for grayscale)
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32')
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32')

    # Normalize pixel values from 0-255 to 0-1
    x_train /= 255.0
    x_test /= 255.0

    print(f"Preprocessed training data shape: {x_train.shape}")
    print("Building CNN model...")

    # Build CNN model architecture
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])

    # Compile the model
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Model summary:")
    model.summary()

    print("\nStarting model training...")
    # Train the model
    # Note: 5 epochs is generally enough to get >98% accuracy on MNIST
    history = model.fit(x_train, y_train, 
                        epochs=5, 
                        batch_size=128,
                        validation_split=0.1,
                        verbose=1)

    print("\nEvaluating model on test set...")
    # Evaluate the model
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    # Save the trained model
    model_filename = 'digit_model.keras'
    model.save(model_filename)
    print(f"\nModel successfully saved to {model_filename}")

if __name__ == '__main__':
    main()
