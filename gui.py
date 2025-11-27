import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

# Load the trained model
MODEL_PATH = "saved_model/mnist_model.h5"
model = load_model(MODEL_PATH)

# Predict function
def predict_digit(image_path):
    img = load_img(image_path, color_mode="grayscale", target_size=(28, 28))
    img = img_to_array(img)
    img = img.reshape(1, 28, 28, 1)
    img = img / 255.0
    prediction = model.predict(img)
    return np.argmax(prediction)

# Handle upload button
def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")]
    )
    if file_path:
        # Display the image
        img = Image.open(file_path)
        img = img.resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)
        image_label.config(image=img_tk)
        image_label.image = img_tk

        # Predict
        result = predict_digit(file_path)
        result_label.config(text=f"Predicted Digit: {result}")

# GUI window
window = tk.Tk()
window.title("Handwritten Digit Recognition")
window.geometry("300x400")

upload_btn = tk.Button(window, text="Upload Image", command=upload_image)
upload_btn.pack(pady=10)

image_label = tk.Label(window)
image_label.pack()

result_label = tk.Label(window, text="", font=("Arial", 16))
result_label.pack(pady=10)

window.mainloop()