import numpy as np
from tensorflow import keras
from PIL import Image

def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")  # convert to grayscale
    img = img.resize((28, 28))  # resize
    img_array = np.array(img)
    img_array = 255 - img_array  # invert colors (MNIST style)
    img_array = img_array / 255.0  # normalize
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

def predict_digit(model, processed_img):
    prediction = model.predict(processed_img)
    return np.argmax(prediction)