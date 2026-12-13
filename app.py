import os
import base64
from io import BytesIO
import numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image
import cv2
import tensorflow as tf

app = Flask(__name__)

# Load the trained model globally when app starts
MODEL_PATH = 'digit_model.keras'
model = None

if os.path.exists(MODEL_PATH):
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Warning: Model {MODEL_PATH} not found. Please run train.py first.")

def preprocess_image(base64_string):
    """
    Preprocess the base64 image from the canvas to match MNIST format.
    MNIST digits are centered 20x20 pixels in a 28x28 image.
    """
    # Remove the data URL prefix if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
        
    # Decode base64 to image
    img_data = base64.b64decode(base64_string)
    img = Image.open(BytesIO(img_data))
    
    # Convert PIL Image to OpenCV format (numpy array)
    img_array = np.array(img)
    
    # Check if the image has an alpha channel (RGBA), if so extract it or convert appropriately
    # The frontend canvas sends a transparent background with white stroke if not explicitly filled
    # So the alpha channel or extracting white pixels is important.
    if len(img_array.shape) == 3 and img_array.shape[2] == 4:
        # Create a black background
        black_bg = np.zeros_like(img_array[:, :, :3])
        
        # Use alpha channel as mask
        alpha = img_array[:, :, 3] / 255.0
        
        # Blend drawing (which should be white) onto black background
        for c in range(3):
            black_bg[:, :, c] = img_array[:, :, c] * alpha
            
        # Convert to grayscale
        gray = cv2.cvtColor(black_bg, cv2.COLOR_RGB2GRAY)
    else:
        # If RGB, just convert to grayscale
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Threshold to make it strictly binary (black and white)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    
    # Find contours to get the bounding box of the digit
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None # Empty canvas
        
    # Get the bounding box of the largest contour or all contours combined
    x_min, y_min = img_array.shape[1], img_array.shape[0]
    x_max, y_max = 0, 0
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)
        
    # Crop the image to the bounding box
    cropped = thresh[y_min:y_max, x_min:x_max]
    
    # To keep aspect ratio, make it a square by padding the smaller dimension
    h, w = cropped.shape
    
    if h > w:
        pad_width = (h - w) // 2
        padded = np.pad(cropped, ((0, 0), (pad_width, h - w - pad_width)), mode='constant', constant_values=0)
    elif w > h:
        pad_height = (w - h) // 2
        padded = np.pad(cropped, ((pad_height, w - h - pad_height), (0, 0)), mode='constant', constant_values=0)
    else:
        padded = cropped
        
    # Resize to 20x20 (MNIST digits are bounded in 20x20)
    resized = cv2.resize(padded, (20, 20), interpolation=cv2.INTER_AREA)
    
    # Pad to 28x28 to match MNIST input size (4 pixels on each side)
    final_image = np.pad(resized, ((4, 4), (4, 4)), mode='constant', constant_values=0)
    
    # Normalize pixel values to 0-1
    final_image = final_image.astype('float32') / 255.0
    
    # Reshape to (1, 28, 28, 1) for the CNN
    final_input = final_image.reshape(1, 28, 28, 1)
    
    return final_input

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded on server."}), 500
        
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image provided."}), 400
        
    try:
        # Preprocess the image
        img_array = preprocess_image(data['image'])
        
        if img_array is None:
            return jsonify({"error": "Empty canvas. Please draw a digit."}), 400
            
        # Predict
        predictions = model.predict(img_array)[0]
        
        # Get the predicted digit and confidence
        predicted_digit = int(np.argmax(predictions))
        confidence = float(np.max(predictions))
        
        # Format probabilities for all digits
        probabilities = {str(i): float(predictions[i] * 100) for i in range(10)}
        
        return jsonify({
            "digit": predicted_digit,
            "confidence": round(confidence * 100, 2),
            "probabilities": probabilities
        })
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({"error": "Unable to make prediction. Please try again."}), 500

if __name__ == '__main__':
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
