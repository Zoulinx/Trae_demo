import streamlit as st
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torch
from dinov3_utils import load_model, get_heatmap
from streamlit_image_coordinates import streamlit_image_coordinates
import io
import tkinter as tk
from tkinter import filedialog
import os

st.set_page_config(page_title="DINOv3 Visualizer", layout="wide")

st.title("DINOv3 Attention/Similarity Visualizer")
st.markdown("""
Upload an image and click on any point to visualize the cosine similarity of that point's features 
with the rest of the image using DINOv3.
""")

# Sidebar
st.sidebar.header("Configuration")

# Session state for model path
if 'model_path' not in st.session_state:
    st.session_state.model_path = ""

# Function to select file
def select_file():
    try:
        root = tk.Tk()
        root.withdraw() # Hide main window
        root.wm_attributes('-topmost', 1) # Make sure it appears on top
        file_path = filedialog.askopenfilename(master=root, filetypes=[("Model Weights", "*.pth"), ("All Files", "*.*")])
        root.destroy()
        return file_path
    except Exception:
        return None

# Option 1: Input text manually
model_path_input = st.sidebar.text_input("Local Model Path", value=st.session_state.model_path, placeholder="e.g., C:/models/dinov3-vits16/pytorch_model.pth")

# Option 2: Button to select file
if st.sidebar.button("📂 Select Model File (.pth)"):
    selected = select_file()
    if selected:
        st.session_state.model_path = selected
        st.rerun()

# Architecture Selection (Fallback)
st.sidebar.markdown("---")
st.sidebar.subheader("Advanced")
model_arch = st.sidebar.selectbox(
    "Model Architecture (Fallback)",
    options=["Auto-detect", "ViT-S/16", "ViT-B/16", "ViT-L/16", "ViT-L/14", "ViT-H/14"],
    help="Select the model architecture if config.json is missing. Only used if auto-detection fails."
)

# Sync input text with session state if user typed manually
if model_path_input != st.session_state.model_path:
    st.session_state.model_path = model_path_input

model_name = st.session_state.model_path

if model_name:
    st.sidebar.success(f"Selected: {model_name}")
else:
    st.sidebar.warning("Please enter or select a local DINOv3 model folder.")
    st.stop()

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.info(f"Running on: {device}")

# Load model (Force offline=True)
with st.spinner(f"Loading model from {model_name}..."):
    model, processor = load_model(model_name, offline=True, target_arch=model_arch)


if model is None:
    st.error("Failed to load model. Please check the model name.")
    st.stop()

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    
    # Layout: Left for Input, Right for Output
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Image")
        st.caption("Click on the image to select a query point.")
        
        # Display image and capture click
        # Note: streamlit_image_coordinates displays the image.
        # We use a unique key to avoid conflicts.
        value = streamlit_image_coordinates(image, key="input_image")
        
        if value:
            x, y = value["x"], value["y"]
            st.success(f"Selected Point: ({x}, {y})")
            
            # Draw a circle on the selected point for visual feedback (optional, but good)
            # Actually, the click is transient, so we might want to re-display the image with the point?
            # But streamlit_image_coordinates is the display. 
            # We can just show the result in col2.

    with col2:
        st.subheader("Visualization")
        if value:
            x, y = value["x"], value["y"]
            
            with st.spinner("Computing heatmap..."):
                heatmap = get_heatmap(model, processor, image, (x, y), device=device)
            
            if heatmap is not None:
                # Plotting
                fig, ax = plt.subplots(figsize=(6, 6))
                
                # Display original image
                ax.imshow(image)
                
                # Overlay heatmap
                # We want high similarity to be hot (red), low to be cold (blue)
                # Alpha blending
                ax.imshow(heatmap, cmap='jet', alpha=0.5)
                
                # Mark the clicked point
                ax.plot(x, y, 'bx', markersize=10, markeredgewidth=2) # 'bx' = blue x
                
                ax.axis('off')
                st.pyplot(fig)
                
                # Option to show raw heatmap
                with st.expander("Show raw heatmap"):
                    st.image(heatmap, clamp=True, caption="Raw Cosine Similarity")
        else:
            st.info("Waiting for click...")

else:
    st.info("Please upload an image to get started.")

