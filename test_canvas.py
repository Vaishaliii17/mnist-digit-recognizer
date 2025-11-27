import streamlit as st
from streamlit_drawable_canvas import st_canvas

st.title("Canvas Test")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=10,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

st.write("Canvas loaded!")