import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageDraw, ImageGrab, ImageOps
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# -----------------------------
# Load Model
# -----------------------------
MODEL_PATH = "saved_model/mnist_model.h5"
model = load_model(MODEL_PATH)


# -----------------------------
# Preprocessing for Better Accuracy
# -----------------------------
def preprocess_image(img):
    img = np.array(img)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Invert (white digit on black)
    gray = cv2.bitwise_not(gray)

    # Threshold to remove noise
    _, th = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

    # Find bounding box of the digit
    coords = cv2.findNonZero(th)
    x, y, w, h = cv2.boundingRect(coords)

    digit = th[y:y+h, x:x+w]

    # Resize to 20x20 while keeping aspect ratio
    resized = cv2.resize(digit, (20, 20), interpolation=cv2.INTER_AREA)

    # Add padding to make 28x28
    padded = np.pad(resized, ((4,4),(4,4)), "constant", constant_values=0)

    # Normalize
    padded = padded / 255.0
    padded = padded.reshape(1, 28, 28, 1)

    return padded


# -----------------------------
# Predict Digit
# -----------------------------
def predict_digit(img):
    processed = preprocess_image(img)
    prediction = model.predict(processed)[0]
    return np.argmax(prediction), prediction


# -----------------------------
# GUI Class
# -----------------------------
class DigitApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognition")
        self.root.geometry("900x600")
        self.root.configure(bg="#F2F2F2")

        # Drawing canvas
        self.canvas = tk.Canvas(self.root, width=400, height=400, bg="white", cursor="cross")
        self.canvas.pack(side=tk.LEFT, padx=20, pady=20)

        self.canvas.bind("<B1-Motion>", self.draw)

        self.image = Image.new("RGB", (400, 400), "white")
        self.draw_w = ImageDraw.Draw(self.image)

        # Right side UI
        self.right_frame = tk.Frame(self.root, bg="#F2F2F2")
        self.right_frame.pack(side=tk.RIGHT, padx=20)

        self.label = tk.Label(self.right_frame, text="Draw a digit (0–9)", font=("Arial", 20), bg="#F2F2F2")
        self.label.pack(pady=20)

        # Buttons
        tk.Button(self.right_frame, text="Predict", font=("Arial", 16), bg="#4CAF50", fg="white",
                  command=self.predict).pack(pady=10)

        tk.Button(self.right_frame, text="Clear", font=("Arial", 16), bg="#FF5733", fg="white",
                  command=self.clear_canvas).pack(pady=10)

        tk.Button(self.right_frame, text="Save Drawing", font=("Arial", 14), command=self.save_image).pack(pady=10)

        tk.Button(self.right_frame, text="Upload Image", font=("Arial", 14), command=self.upload_image).pack(pady=10)

        self.result_label = tk.Label(self.right_frame, text="", font=("Arial", 30), bg="#F2F2F2")
        self.result_label.pack(pady=20)

    # Draw on canvas
    def draw(self, event):
        x, y = event.x, event.y
        r = 8
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black")
        self.draw_w.ellipse([x-r, y-r, x+r, y+r], fill="black")

    # Clear canvas
    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("RGB", (400, 400), "white")
        self.draw_w = ImageDraw.Draw(self.image)
        self.result_label.config(text="")

    # Predict the drawn digit
    def predict(self):
        img = self.image.copy()
        digit, prob = predict_digit(img)

        # Show result
        self.result_label.config(text=f"Prediction: {digit}")

        # Show probability graph
        plt.figure(figsize=(4,3))
        plt.bar(range(10), prob)
        plt.title("Prediction Probabilities")
        plt.xlabel("Digit")
        plt.ylabel("Confidence")
        plt.show()

    # Save the drawing
    def save_image(self):
        file = filedialog.asksaveasfilename(defaultextension=".png")
        if file:
            self.image.save(file)

    # Upload external image
    def upload_image(self):
        file = filedialog.askopenfilename()
        if file:
            img = Image.open(file).resize((400, 400))
            digit, prob = predict_digit(img)

            self.result_label.config(text=f"Prediction: {digit}")

            # Prob graph
            plt.figure(figsize=(4,3))
            plt.bar(range(10), prob)
            plt.title("Prediction Probabilities")
            plt.xlabel("Digit")
            plt.ylabel("Confidence")
            plt.show()


# -----------------------------
# Run App
# -----------------------------
root = tk.Tk()
app = DigitApp(root)
root.mainloop()