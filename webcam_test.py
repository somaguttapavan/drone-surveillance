
import streamlit as st
from streamlit_webrtc import webrtc_streamer

st.set_page_config(page_title="Webcam Test", layout="wide")
st.title("Live Webcam Test")

st.write("Click START and allow camera access when prompted.")

webrtc_streamer(
    key="webcam-test",
    media_stream_constraints={
        "video": True,
        "audio": False,
    },
)

