# mnist-digit-recognizer MNIST Digit Recognizer 🖌️

A Streamlit web app to recognize handwritten digits using a trained MNIST model (Keras/TensorFlow).  
Users can **draw digits**, **upload images**, or **capture from webcam** and get predictions along with confidence graphs.

---

## Features

- **Draw Digit**: Draw digits on a canvas for prediction.
- **Upload Image**: Upload PNG/JPG images of digits.
- **Webcam Capture**: Capture digits using a webcam.
- **Prediction History**: See last 10 predictions with thumbnails, confidence, and timestamps.
- **Training Metrics**: Visualize accuracy & loss from training history.

---

## Requirements

- Python 3.10+
- Packages in `requirements.txt`:

```bash
streamlit
tensorflow
pillow
numpy
matplotlib
streamlit-drawable-canvas
