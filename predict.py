import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# Get the directory where this script resides
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Correct paths relative to this file
MODEL_PATH = os.path.join(BASE_DIR, "saved_model", "mnist_model.h5")
IMAGE_PATH = os.path.join(BASE_DIR, "digit.png")

# Load the trained model
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Failed to load model: {e}")
    exit(1)

def predict_digit(image_path):
    try:
        img = load_img(image_path, color_mode="grayscale", target_size=(28, 28))
    except FileNotFoundError:
        print(f"Image file not found: {image_path}")
        return None

    img = img_to_array(img)
    img = img.reshape(1, 28, 28, 1)
    img = img / 255.0

    prediction = model.predict(img)
    return np.argmax(prediction)

if __name__ == "__main__":
    result = predict_digit(IMAGE_PATH)
    if result is not None:
        print("Predicted Digit:", result)