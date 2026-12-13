# Handwritten Digit Recognition 

A complete, ready-to-run Deep Learning web application for handwritten digit recognition using TensorFlow, Keras, and Flask.

## 1. Project Overview

This project allows a user to draw a digit from 0 to 9 on a web-based HTML5 canvas. The drawing is then sent to a Flask backend where it is preprocessed and evaluated by a trained Convolutional Neural Network (CNN). The application predicts which digit was drawn and displays the result alongside its confidence and probabilities for all possible digits.

## 2. Technologies Used

* **Deep Learning**: Python, TensorFlow, Keras
* **Backend**: Flask, NumPy, OpenCV (cv2), Pillow
* **Frontend**: HTML5, CSS3, JavaScript, HTML Canvas API
* **Dataset**: MNIST Handwritten Digit Database

## 3. How the CNN Works

A Convolutional Neural Network (CNN) is a class of deep neural networks, most commonly applied to analyzing visual imagery.
1. **Convolutional Layers** apply filters to the input image to extract features like edges and curves.
2. **Pooling Layers** reduce the spatial dimensions, retaining only the most important information, making the network computationally efficient.
3. **Dense Layers** combine the features extracted by convolutional layers to make the final prediction.

## 4. MNIST Dataset

The MNIST database is a large database of handwritten digits that is commonly used for training various image processing systems. It contains 60,000 training images and 10,000 testing images. Each image is a 28x28 grayscale image associated with a label from 0 to 9.

## 5. Model Architecture

The CNN used in this project has the following architecture:
* `Conv2D` (32 filters, 3x3) - Extracts low-level features.
* `MaxPooling2D` (2x2) - Downsamples the image.
* `Conv2D` (64 filters, 3x3) - Extracts higher-level features.
* `MaxPooling2D` (2x2) - Further downsamples the image.
* `Flatten` - Converts the 2D feature maps into a 1D vector.
* `Dense` (128 units, ReLU) - Fully connected layer for reasoning.
* `Dropout` (0.5) - Prevents overfitting.
* `Dense` (10 units, Softmax) - Output layer providing probabilities for the 10 digit classes.

## 6. Installation

1. Clone or download this project.
2. Navigate to the project directory:
   ```bash
   cd digit-recognition
   ```
3. Install the required Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 7. Model Training

Before running the web application, you must train the CNN and generate the `digit_model.keras` file.

Run the following command:
```bash
python train.py
```
This will download the MNIST dataset (if not already cached), preprocess the data, train the CNN for 5 epochs, evaluate its accuracy, and save the trained model to `digit_model.keras`.

## 8. How to Start Flask

Once the model is generated, start the Flask web server:
```bash
python app.py
```
The server will start on `http://127.0.0.1:5000` (or `http://localhost:5000`).

## 9. How to Use the Application

1. Open your web browser and go to `http://127.0.0.1:5000`.
2. Draw a digit from 0 to 9 in the large black drawing canvas using your mouse, trackpad, or touch screen.
3. Click the **"Predict Digit"** button.
4. The prediction will appear prominently on the right side of the screen, along with the confidence percentage and a bar chart showing the probabilities for each digit.
5. Click **"Clear"** to erase the canvas and draw another digit.

## 10. Project Structure

```text
digit-recognition/
│
├── app.py                 # Flask backend server
├── train.py               # CNN model training script
├── digit_model.keras      # Trained model (generated after running train.py)
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
│
├── templates/
│   └── index.html         # Frontend HTML layout
│
└── static/
    ├── style.css          # Frontend styling
    └── script.js          # Frontend interactions and API requests
```

## 11. Example Prediction

When you draw a "7" and click Predict Digit:
* The canvas image is sent to `/predict`.
* The backend extracts the drawn stroke, bounds it, crops it, centers it in a 20x20 box, and pads it to 28x28 (matching the exact preprocessing of the MNIST dataset).
* The CNN evaluates the 28x28 array.
* The frontend receives the JSON response and updates the UI.
* You see a large "7" on the screen with "Confidence: 99.2%".

## 12. Future Improvements

* Support for custom datasets to recognize symbols or letters.
* Real-time prediction as the user draws (debounced).
* Data augmentation during training for improved robustness to angled drawing.
