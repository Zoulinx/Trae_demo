import streamlit as st
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torch
from dinov3_utils import load_model, get_heatmap, compute_shortest_path
from streamlit_image_coordinates import streamlit_image_coordinates
import io
import tkinter as tk
from tkinter import filedialog
import os
import time

st.set_page_config(page_title="DINOv3 Visualizer & Navigator", layout="wide")

st.title("DINOv3 Vision Hub")

# Sidebar - Mode Selection
mode = st.sidebar.radio("Mode", ["Similarity Visualizer", "Navigation Game"], index=0)

# Sidebar - Configuration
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

# --- Visualization Mode ---
if mode == "Similarity Visualizer":
    st.markdown("""
    Upload an image and click on any point to visualize the cosine similarity of that point's features 
    with the rest of the image using DINOv3.
    """)
    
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
            
            value = streamlit_image_coordinates(image, key="vis_input_image")
            
            if value:
                x, y = value["x"], value["y"]
                st.success(f"Selected Point: ({x}, {y})")

        with col2:
            st.subheader("Visualization")
            if value:
                x, y = value["x"], value["y"]
                
                with st.spinner("Computing heatmap..."):
                    heatmap = get_heatmap(model, processor, image, (x, y), device=device)
                
                if heatmap is not None:
                    # Plotting
                    fig, ax = plt.subplots(figsize=(6, 6))
                    ax.imshow(image)
                    ax.imshow(heatmap, cmap='jet', alpha=0.5)
                    ax.plot(x, y, 'bx', markersize=10, markeredgewidth=2)
                    ax.axis('off')
                    st.pyplot(fig)
                    
                    with st.expander("Show raw heatmap"):
                        st.image(heatmap, clamp=True, caption="Raw Cosine Similarity")
            else:
                st.info("Waiting for click...")
    else:
        st.info("Please upload an image to get started.")

# --- Navigation Game Mode ---
elif mode == "Navigation Game":
    st.header("🚗 AI Auto-Navigation Game")
    st.markdown("""
    **Instructions:**
    1.  **Define Road**: Click on the road surface to tell the AI what "drivable" looks like.
    2.  **Set Route**: Select a Start Point and an End Point.
    3.  **Drive**: Watch the AI plan the optimal path based on visual similarity!
    """)
    
    # Game State Management
    if 'game_step' not in st.session_state:
        st.session_state.game_step = 'set_road' # set_road, set_start, set_end, ready
    if 'road_pos' not in st.session_state:
        st.session_state.road_pos = None
    if 'start_pos' not in st.session_state:
        st.session_state.start_pos = None
    if 'end_pos' not in st.session_state:
        st.session_state.end_pos = None
    if 'game_heatmap' not in st.session_state:
        st.session_state.game_heatmap = None
    
    # Controls
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("1. Set Road Texture", type="primary" if st.session_state.game_step == 'set_road' else "secondary"):
        st.session_state.game_step = 'set_road'
    if c2.button("2. Set Start Point", type="primary" if st.session_state.game_step == 'set_start' else "secondary"):
        st.session_state.game_step = 'set_start'
    if c3.button("3. Set End Point", type="primary" if st.session_state.game_step == 'set_end' else "secondary"):
        st.session_state.game_step = 'set_end'
    if c4.button("🔄 Reset Game"):
        st.session_state.road_pos = None
        st.session_state.start_pos = None
        st.session_state.end_pos = None
        st.session_state.game_heatmap = None
        st.session_state.game_step = 'set_road'
        st.rerun()

    uploaded_file = st.file_uploader("Choose a game map (image)...", type=["jpg", "png", "jpeg"], key="game_upload")
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        w, h = image.size
        
        # Display instructions based on step
        if st.session_state.game_step == 'set_road':
            st.info("👉 Click on the **ROAD** surface to extract features.")
        elif st.session_state.game_step == 'set_start':
            st.info("👉 Click to set the **START** position.")
        elif st.session_state.game_step == 'set_end':
            st.info("👉 Click to set the **DESTINATION**.")
        
        # Image Interaction
        # We use a dynamic key based on the game step. 
        # This ensures that when the step changes (e.g., from 'set_road' to 'set_start'), 
        # the component is reset and the previous click doesn't trigger the next step automatically.
        click_key = f"game_click_{st.session_state.game_step}"
        value = streamlit_image_coordinates(image, key=click_key)
        
        # Handle Clicks
        if value:
            click_x, click_y = value["x"], value["y"]
            
            # Update state based on current step
            # We use a simple timestamp or change check could be better, 
            # but here we just check if it's a new click or we accept re-clicking.
            
            if st.session_state.game_step == 'set_road':
                st.session_state.road_pos = (click_x, click_y)
                with st.spinner("Analyzing road features..."):
                    try:
                        heatmap = get_heatmap(model, processor, image, (click_x, click_y), device=device)
                        if heatmap is None:
                            st.error("Failed to generate heatmap. Please try another point.")
                            st.stop()
                        st.session_state.game_heatmap = heatmap
                    except Exception as e:
                        st.error(f"Error during heatmap generation: {e}")
                        st.stop()
                
                st.success("Road texture learned! Now set the Start point.")
                st.session_state.game_step = 'set_start'
                st.rerun()
                
            elif st.session_state.game_step == 'set_start':
                st.session_state.start_pos = (click_x, click_y)
                st.success("Start point set! Now set the End point.")
                st.session_state.game_step = 'set_end'
                st.rerun()
                
            elif st.session_state.game_step == 'set_end':
                st.session_state.end_pos = (click_x, click_y)
                st.success("Destination set! Ready to drive.")
                st.session_state.game_step = 'ready'
                st.rerun()

        # Display Status
        st.write("---")
        status_col1, status_col2 = st.columns([1, 2])
        
        with status_col1:
            st.markdown(f"**Road Sample:** {st.session_state.road_pos}")
            st.markdown(f"**Start:** {st.session_state.start_pos}")
            st.markdown(f"**End:** {st.session_state.end_pos}")
            
            # Show Start Driving button if we have all necessary points
            # We check if start and end are set, regardless of the explicit 'ready' step string
            ready_to_drive = (st.session_state.start_pos is not None and 
                              st.session_state.end_pos is not None and 
                              st.session_state.game_heatmap is not None)
            
            if ready_to_drive:
                if st.button("🚀 START DRIVING", type="primary"):
                    with st.spinner("Calculating optimal route..."):
                        # Run Pathfinding
                        path = compute_shortest_path(
                            st.session_state.game_heatmap, 
                            st.session_state.start_pos, 
                            st.session_state.end_pos
                        )
                    
                    if path:
                        st.success("Route found! Driving...")
                        # Animation Placeholder
                        anim_placeholder = st.empty()
                        
                        # Animate
                        # We will plot the frame on matplotlib and display it
                        fig, ax = plt.subplots(figsize=(8, 8))
                        ax.imshow(image)
                        ax.axis('off')
                        
                        # Plot full path faintly
                        path_x = [p[0] for p in path]
                        path_y = [p[1] for p in path]
                        ax.plot(path_x, path_y, 'w--', linewidth=1, alpha=0.5)
                        
                        # Car marker
                        car, = ax.plot([], [], 'ro', markersize=12, markeredgecolor='white', markeredgewidth=2)
                        
                        # Display loop
                        step_size = max(1, len(path) // 20) # Limit frames for performance
                        for i in range(0, len(path), step_size):
                            curr_x, curr_y = path[i]
                            # Update car data
                            car.set_data([curr_x], [curr_y])
                            
                            # Render to image
                            buf = io.BytesIO()
                            fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                            buf.seek(0)
                            anim_placeholder.image(buf)
                            time.sleep(0.05)
                        
                        # Final frame (ensure we reach exact end)
                        car.set_data([path[-1][0]], [path[-1][1]])
                        buf = io.BytesIO()
                        fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                        buf.seek(0)
                        anim_placeholder.image(buf)
                        st.balloons()
                        plt.close(fig) # Cleanup
                        
                    else:
                        st.error("No path found! The road might be disconnected or similarity is too low.")
        
        with status_col2:
            # Visualization of current state
            if st.session_state.game_heatmap is not None:
                # Show Map with markers
                fig, ax = plt.subplots(figsize=(8, 8))
                ax.imshow(image)
                # Overlay heatmap
                ax.imshow(st.session_state.game_heatmap, cmap='jet', alpha=0.4)
                
                # Markers
                if st.session_state.road_pos:
                    ax.plot(st.session_state.road_pos[0], st.session_state.road_pos[1], 'yx', markersize=10, markeredgewidth=2, label="Road Sample")
                if st.session_state.start_pos:
                    ax.plot(st.session_state.start_pos[0], st.session_state.start_pos[1], 'go', markersize=12, label="Start")
                if st.session_state.end_pos:
                    ax.plot(st.session_state.end_pos[0], st.session_state.end_pos[1], 'r*', markersize=15, label="End")
                
                ax.legend(loc='upper right')
                ax.axis('off')
                st.pyplot(fig)
                plt.close(fig) # Cleanup
            else:
                st.image(image, caption="Game Map")

    else:
        st.info("Upload a map image to play!")

