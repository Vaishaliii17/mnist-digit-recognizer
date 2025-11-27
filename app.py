import streamlit as st
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

# ---------------------------
# Session state setup
# ---------------------------
if "rerun_trigger" not in st.session_state:
    st.session_state.rerun_trigger = False

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []  
    # Each entry: {"digit": int, "confidence": float, "image": PIL.Image, "time": str}

def rerun():
    """Trigger a rerun by toggling the session state variable."""
    st.session_state.rerun_trigger = not st.session_state.rerun_trigger

# ---------------------------
# CONFIG
# ---------------------------
MODEL_FILENAME = "mnist_model.h5"
HISTORY_JSON = "history.json"
HISTORY_NPY = "history.npy"
CANVAS_SIZE = 280

# ---------------------------
# Helpers
# ---------------------------
def app_root():
    return os.path.dirname(__file__)

def model_path():
    return os.path.join(app_root(), MODEL_FILENAME)

@st.cache_resource
def load_mnist_model():
    return load_model(model_path())

def preprocess(img_pil):
    img = img_pil.convert("L")        # grayscale
    img = ImageOps.invert(img)        # invert for MNIST format
    img = img.resize((28, 28))
    arr = np.array(img).astype(np.float32) / 255.0
    return arr.reshape(1, 28, 28, 1), img

def predict(model_input):
    model = load_mnist_model()
    probs = model.predict(model_input, verbose=0)[0]
    digit = int(np.argmax(probs))
    conf = float(np.max(probs))
    return digit, conf, probs

def show_probability_graph(probabilities):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(10), probabilities)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("Confidence")
    ax.set_title("Prediction Confidence")
    st.pyplot(fig)

def load_history():
    root = app_root()
    json_path = os.path.join(root, HISTORY_JSON)
    npy_path = os.path.join(root, HISTORY_NPY)

    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            return json.load(f)
    if os.path.exists(npy_path):
        return np.load(npy_path, allow_pickle=True).tolist()
    return None

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    if "accuracy" in history:
        axes[0].plot(history["accuracy"], label="train")
    if "val_accuracy" in history:
        axes[0].plot(history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()

    # Loss
    axes[1].plot(history["loss"], label="train")
    if "val_loss" in history:
        axes[1].plot(history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()

    st.pyplot(fig)

# ---------------------------
# STREAMLIT UI CONFIG
# ---------------------------
st.set_page_config(page_title="MNIST Digit Recognizer", layout="wide")

st.sidebar.title("MNIST Web App")
page = st.sidebar.radio("Navigation", ["Draw Digit", "Upload Image", "Webcam", "Training Metrics"])

st.sidebar.markdown("---")
st.sidebar.write("Model file:")
st.sidebar.code(MODEL_FILENAME)

if os.path.exists(model_path()):
    st.sidebar.success("Model loaded")
else:
    st.sidebar.error("Model missing")

# ---------------------------
# Enhanced Styled Prediction History Sidebar
# ---------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("## 📝 Prediction History (Last 10)")
st.sidebar.markdown("Keep track of your recent digit predictions.")

if st.session_state.prediction_history:
    for entry in reversed(st.session_state.prediction_history[-10:]):
        with st.sidebar.container():
            col1, col2, col3 = st.columns([1, 2, 2])
            
            # Thumbnail
            col1.image(entry["image"], use_column_width=True, output_format="PNG")
            
            # Digit & confidence
            col2.markdown(f"**Digit:** `{entry['digit']}`  \n**Conf:** `{entry['confidence']:.2f}`")
            
            # Timestamp
            col3.caption(f"⏰ {entry['time']}")
            
            # Spacing between entries
            st.sidebar.markdown("&nbsp;", unsafe_allow_html=True)
else:
    st.sidebar.write("No predictions yet.")

# ---------------------------
# PAGE 1 — DRAW DIGIT
# ---------------------------
if page == "Draw Digit":
    st.title("🖌️ Draw a Digit")

    col1, col2 = st.columns([2, 1])

    with col1:
        canvas = st_canvas(
            stroke_width=15,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=CANVAS_SIZE,
            width=CANVAS_SIZE,
            drawing_mode="freedraw",
            key="canvas_draw",
        )

    with col2:
        if st.button("Clear Canvas"):
            rerun()
        st.info("Tip: Draw thick lines for best accuracy.")

    if st.button("Predict Digit"):
        if canvas.image_data is not None:
            img = canvas.image_data.astype(np.uint8)
            if img.shape[2] == 4:
                img = img[:, :, :3]
            pil_img = Image.fromarray(img)

            model_input, processed_img = preprocess(pil_img)
            digit, conf, probs = predict(model_input)

            thumbnail = processed_img.resize((50, 50))
            st.session_state.prediction_history.append({
                "digit": digit,
                "confidence": conf,
                "image": thumbnail,
                "time": datetime.now().strftime("%H:%M:%S")
            })

            st.subheader(f"Predicted: **{digit}** (confidence {conf:.2f})")
            st.image(processed_img.resize((200, 200)), caption="Processed 28×28 Image")
            st.write("### Prediction Confidence Graph")
            show_probability_graph(probs)

            rerun()
        else:
            st.warning("Draw something first!")

# ---------------------------
# PAGE 2 — UPLOAD IMAGE
# ---------------------------
elif page == "Upload Image":
    st.title("📤 Upload an Image")

    upl = st.file_uploader("Upload digit image", type=["png", "jpg", "jpeg"])

    if upl:
        img = Image.open(upl)
        st.image(img, caption="Uploaded Image", width=200)

        model_input, processed_img = preprocess(img)
        digit, conf, probs = predict(model_input)

        thumbnail = processed_img.resize((50, 50))
        st.session_state.prediction_history.append({
            "digit": digit,
            "confidence": conf,
            "image": thumbnail,
            "time": datetime.now().strftime("%H:%M:%S")
        })

        st.subheader(f"Predicted: **{digit}** (confidence {conf:.2f})")
        st.image(processed_img.resize((200, 200)), caption="Processed 28×28 Image")
        st.write("### Prediction Confidence Graph")
        show_probability_graph(probs)

# ---------------------------
# PAGE 3 — WEBCAM CAPTURE
# ---------------------------
elif page == "Webcam":
    st.title("📷 Webcam Capture")

    cam_img = st.camera_input("Capture digit")

    if cam_img:
        img = Image.open(cam_img)
        st.image(img, caption="Captured Image", width=200)

        model_input, processed_img = preprocess(img)
        digit, conf, probs = predict(model_input)

        thumbnail = processed_img.resize((50, 50))
        st.session_state.prediction_history.append({
            "digit": digit,
            "confidence": conf,
            "image": thumbnail,
            "time": datetime.now().strftime("%H:%M:%S")
        })

        st.subheader(f"Predicted: **{digit}** (confidence {conf:.2f})")
        st.image(processed_img.resize((200, 200)), caption="Processed 28×28 Image")
        st.write("### Prediction Confidence Graph")
        show_probability_graph(probs)

# ---------------------------
# PAGE 4 — TRAINING METRICS
# ---------------------------
elif page == "Training Metrics":
    st.title("📈 Training Accuracy & Loss")

    history = load_history()

    if history is None:
        st.warning("Training history not found.")
        st.info("Save training history as `history.json` or `history.npy` inside `src/`.")
    else:
        plot_history(history)
        if "val_accuracy" in history:
            st.metric("Final Validation Accuracy", f"{history['val_accuracy'][-1]:.4f}")

st.write("---")
st.caption("MNIST Digit Recognizer — Final Year Project")