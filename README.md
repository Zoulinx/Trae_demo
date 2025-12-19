# DINOv3 Visualization Tool

This project provides a web interface to visualize the internal representations of DINOv3 models. It allows users to upload an image, click on a specific point, and see the cosine similarity heatmap of that point's features against the rest of the image.

## Features

- **Interactive UI**: Built with Streamlit for easy usage.
- **Model Support**: 
    - Supports loading models from Hugging Face Hub (e.g., `facebook/dinov3-vits16-pretrain-lvd1689m`).
    - **Local Offline Support**: Load models directly from local folders or `.pth` checkpoint files.
    - **Architecture Auto-detection**: Automatically handles standard ViT architectures or falls back to standard configurations if `config.json` is missing.
- **Real-time Visualization**: Computes and overlays the attention/similarity map instantly upon clicking.
- **Robustness**: Handles image resizing and position interpolation automatically.

## Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for faster inference)

## Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Create a virtual environment** (optional but recommended):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Run the Streamlit app**:
    ```bash
    streamlit run app.py
    ```

2.  **Open your browser**: The app usually runs at `http://localhost:8501`.

3.  **Configuration**:
    - **Local Model Path**: You can select a local folder or a `.pth` file using the file browser button.
    - **Offline Mode**: When loading locally, the app works without internet access.
    - **Advanced**: If your model lacks a `config.json`, you can manually specify the architecture (e.g., `ViT-L/16`).

4.  **Interact**:
    - Upload an image.
    - Click on any part of the image to generate the heatmap.

## Notes

- The visualization resizes the input image to be a multiple of the patch size (16 or 14) to ensure accurate feature alignment.
