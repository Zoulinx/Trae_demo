import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoImageProcessor, AutoConfig, ViTImageProcessor
from PIL import Image
import numpy as np
import streamlit as st
import os
try:
    from transformers import Dinov3Config, Dinov3Model
except ImportError:
    Dinov3Config = None
    Dinov3Model = None
    
import json
import heapq
from skimage.transform import resize

# Define standard DINOv3 configurations
DINOV3_CONFIGS = {
    "ViT-S/16": {
        "patch_size": 16, "hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6, "intermediate_size": 1536, "image_size": 224, "num_channels": 3
    },
    "ViT-B/16": {
        "patch_size": 16, "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072, "image_size": 224, "num_channels": 3
    },
    "ViT-L/16": {
        "patch_size": 16, "hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096, "image_size": 224, "num_channels": 3
    },
    "ViT-H/14": {
        "patch_size": 14, "hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16, "intermediate_size": 5120, "image_size": 224, "num_channels": 3
    },
    "ViT-L/14": {
         "patch_size": 14, "hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096, "image_size": 518, "num_channels": 3
    }
}

@st.cache_resource
def load_model(model_name="facebook/dinov3-vits16-pretrain-lvd1689m", offline=False, target_arch="Auto-detect"):
    """
    Load the DINOv3 model and processor.
    Cached by Streamlit to avoid reloading on every interaction.
    
    Args:
        model_name: HuggingFace model ID or local path (folder or file).
        offline: If True, forces loading from local files only.
        target_arch: If "Auto-detect" fails, try to construct model from this architecture name.
    """
    try:
        # If user provided a file path (e.g. .pth), use the directory
        if os.path.isfile(model_name):
            model_dir = os.path.dirname(model_name)
            weights_path = model_name
        else:
            model_dir = model_name
            weights_path = None # Will try to find it automatically or use standard HF loading
            
        # Robustness check for local loading
        if offline:
            if not os.path.exists(model_dir):
                st.error(f"Directory not found: {model_dir}")
                return None, None
            
            # Check for essential HF files
            has_config = os.path.exists(os.path.join(model_dir, "config.json"))
            
            # If config is missing, check if we can recover using target_arch
            if not has_config:
                if target_arch != "Auto-detect" and target_arch in DINOV3_CONFIGS:
                    st.warning(f"⚠️ `config.json` missing. Attempting to load as **{target_arch}** using raw checkpoint...")
                    
                    # 1. Create Config
                    config_params = DINOV3_CONFIGS[target_arch]
                    
                    # Determine which config/model class to use
                    if Dinov3Config is not None:
                        config_class = Dinov3Config
                        model_class = Dinov3Model
                    else:
                        # Fallback to ViTConfig/ViTModel if DINOv3 is not yet in transformers
                        # DINOv3 architecture is largely compatible with standard ViT
                        from transformers import ViTConfig, ViTModel
                        config_class = ViTConfig
                        model_class = ViTModel
                        # DINOv3 might use specific params not in standard ViTConfig (e.g. SwiGLU, etc)
                        # We might need to filter params or rely on ViTConfig ignoring extras?
                        # ViTConfig usually ignores unknown kwargs in __init__ if passed properly?
                        # Actually standard Config classes might error on unknown args if passed as kwargs.
                        # We'll use a subset of known keys for ViT if needed.
                        
                    try:
                        # Try to instantiate config
                        config = config_class(**config_params)
                    except TypeError as e:
                        # If we passed extra params that ViTConfig doesn't like, warn and retry with subset
                        st.warning(f"Config instantiation failed: {e}. Retrying with minimal params.")
                        # Minimal set
                        minimal_params = {k: v for k, v in config_params.items() if k in ["hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "image_size", "patch_size", "num_channels"]}
                        config = config_class(**minimal_params)
                        
                    # 2. Instantiate Model
                    model = model_class(config)

                    # 3. Load Weights
                    if weights_path:
                        state_dict = torch.load(weights_path, map_location="cpu")
                    else:
                        # Find .pth or .bin in folder
                        files = [f for f in os.listdir(model_dir) if f.endswith(".pth") or f.endswith(".bin") or f.endswith(".safetensors")]
                        if not files:
                            st.error("No weight files (.pth, .bin, .safetensors) found in directory.")
                            return None, None
                        weights_path = os.path.join(model_dir, files[0])
                        state_dict = torch.load(weights_path, map_location="cpu")
                    
                    # Handle state_dict keys (remove prefixes if needed)
                    # Often DINO checkpoints have "teacher", "student", or "model" keys.
                    if "model" in state_dict:
                        state_dict = state_dict["model"]
                    elif "teacher" in state_dict:
                        state_dict = state_dict["teacher"]
                        
                    # Remove 'module.' or 'backbone.' prefix if present and not in model
                    # This is a simple heuristic.
                    new_state_dict = {}
                    for k, v in state_dict.items():
                        # DINOv3 might have specific prefixes.
                        # Standard HF keys usually start with "embeddings", "encoder", etc.
                        # Raw DINO keys might differ.
                        # For now, we try direct load.
                        new_state_dict[k] = v
                        
                    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
                    if len(missing) > 0:
                        st.warning(f"Missing keys: {len(missing)}. (e.g., {missing[:3]}...)")
                    
                    model.eval()
                    
                    # 4. Create Processor (Default ViT)
                    processor = ViTImageProcessor(size={"height": config_params["image_size"], "width": config_params["image_size"]}, do_resize=True, do_center_crop=False, do_normalize=True, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
                    
                    return model, processor

                else:
                    st.error(
                        f"⚠️ **config.json not found in {model_dir}**\n\n"
                        "Please select the correct **Model Architecture** in the 'Advanced' sidebar to attempt loading raw checkpoints."
                    )
                    return None, None

        # Load processor (handles image resizing/norm config)
        try:
            processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=offline)
        except OSError:
            st.warning(f"Could not load `preprocessor_config.json`. Using default DINOv3 settings.")
            # Default fallback
            processor = ViTImageProcessor(size={"height": 224, "width": 224}, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])

        # Load model
        model = AutoModel.from_pretrained(model_dir, local_files_only=offline)
        model.eval()
        return model, processor
    except OSError as e:
        if offline:
            st.error(f"Could not find local model at '{model_name}'. Please check the path.")
        else:
            st.error(f"Error loading model '{model_name}': {e}")
        return None, None
    except Exception as e:
        st.error(f"Unexpected error loading model: {e}")
        return None, None

def get_heatmap(model, processor, image, click_pos, device="cpu"):
    """
    Compute cosine similarity heatmap for the clicked position.
    
    Args:
        model: Loaded DINOv3 model.
        processor: Loaded processor.
        image: PIL Image (original).
        click_pos: (x, y) tuple of the click position in the original image.
        device: 'cpu' or 'cuda'.
    
    Returns:
        heatmap: Numpy array of the heatmap (normalized 0-1 or raw similarity).
    """
    if model is None or processor is None:
        return None

    # Move model to device
    model.to(device)

    # 1. Resize image to be multiple of patch_size
    # DINOv3 patch size is usually 16 or 14. We can get it from config.
    patch_size = getattr(model.config, "patch_size", 16)
    
    w, h = image.size
    
    # We want to keep the resolution relatively high but divisible by patch_size
    # Let's respect the original size but round it.
    new_w = (w // patch_size) * patch_size
    new_h = (h // patch_size) * patch_size
    
    # Ensure at least one patch
    new_w = max(new_w, patch_size)
    new_h = max(new_h, patch_size)
    
    resized_image = image.resize((new_w, new_h), resample=Image.BICUBIC)
    
    # 2. Preprocess
    # We override resizing to keep our custom size
    try:
        inputs = processor(
            images=resized_image, 
            return_tensors="pt", 
            do_resize=False, 
            do_center_crop=False
        )
    except Exception:
        # Fallback if overrides are not supported (though they should be for standard processors)
        # Manually normalize if needed or just trust standard call (which might resize)
        st.warning("Could not override processor resize. Falling back to default (might resize to 224x224).")
        inputs = processor(images=resized_image, return_tensors="pt")
        # Update new_w, new_h based on actual input
        # inputs.pixel_values shape: (B, C, H, W)
        new_h, new_w = inputs.pixel_values.shape[2], inputs.pixel_values.shape[3]

    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 3. Forward pass
    with torch.no_grad():
        # DINOv3 / ViT models need interpolation for variable image sizes
        try:
            outputs = model(**inputs, interpolate_pos_encoding=True)
        except TypeError:
            # Fallback if the specific model class doesn't support the argument
            # (though standard HF ViTModel does)
            outputs = model(**inputs)
    
    # 4. Extract features
    last_hidden_states = outputs.last_hidden_state
    # Shape: (1, L, D)
    
    # Determine start of patches (skip CLS and Registers)
    num_registers = getattr(model.config, "num_register_tokens", 0)
    # Usually 1 CLS token + registers
    patch_start = 1 + num_registers
    
    patch_tokens = last_hidden_states[0, patch_start:, :]
    
    # Grid size
    n_h = new_h // patch_size
    n_w = new_w // patch_size
    
    # Check if shapes match
    if patch_tokens.shape[0] != n_h * n_w:
        # This might happen if the model interpolates position embeddings differently 
        # or if there are other tokens.
        # Let's try to infer grid size from token count
        # Assuming square-ish aspect ratio or trusting the input size
        # If mismatch, we might need to handle it.
        # For DINOv2/v3, it should match if we handled resizing correctly.
        pass

    # Normalize features for cosine similarity
    patch_tokens = F.normalize(patch_tokens, dim=-1, p=2)
    
    # Check if we have register tokens and if the patch count is correct
    expected_patches = n_h * n_w
    actual_patches = patch_tokens.shape[0]
    
    if actual_patches != expected_patches:
        st.warning(f"Shape Mismatch: Expected {expected_patches} patches ({n_w}x{n_h}), got {actual_patches}. Trying to auto-reshape.")
        
        # If it's a square number, maybe the grid size is different?
        side = int(actual_patches**0.5)
        if side * side == actual_patches:
             n_h, n_w = side, side
        else:
             # Just use linear index if we can't figure out 2D
             pass
    
    # 5. Map click to patch index
    click_x, click_y = click_pos
    
    # Scale click to new dimensions
    # IMPORTANT: We resized the image to (new_w, new_h) before feeding to model.
    # The click is in (w, h) coordinates.
    scale_x = new_w / w
    scale_y = new_h / h
    
    feat_x = int(click_x * scale_x)
    feat_y = int(click_y * scale_y)
    
    # Clamp
    feat_x = min(max(0, feat_x), new_w - 1)
    feat_y = min(max(0, feat_y), new_h - 1)
    
    # Patch coords
    px = feat_x // patch_size
    py = feat_y // patch_size
    
    # Clamp patch coords
    px = min(max(0, px), n_w - 1)
    py = min(max(0, py), n_h - 1)
    
    target_idx = py * n_w + px
    
    if target_idx >= patch_tokens.shape[0]:
        # Fallback: Clamp to max index if slightly out of bounds due to rounding
        # st.warning(f"Patch index {target_idx} adjusted to {patch_tokens.shape[0]-1}")
        target_idx = patch_tokens.shape[0] - 1
        
    target_feat = patch_tokens[target_idx]
    
    # 6. Compute Similarity
    # (N, D) @ (D,) -> (N,)
    similarity = patch_tokens @ target_feat
    
    # 7. Reshape and Upsample
    # Handle mismatch in reshape if n_h*n_w != N
    if similarity.shape[0] != n_h * n_w:
         # Try to reshape to square if possible
         side = int(similarity.shape[0]**0.5)
         if side * side == similarity.shape[0]:
             similarity_map = similarity.reshape(side, side)
         else:
             st.error(f"Cannot reshape similarity map of size {similarity.shape[0]} to ({n_h}, {n_w})")
             return None
    else:
        similarity_map = similarity.reshape(n_h, n_w)
    
    # Upsample to original image size
    similarity_map = similarity_map.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
    
    heatmap = F.interpolate(
        similarity_map, 
        size=(h, w), 
        mode='bilinear', 
        align_corners=False
    )
    
    heatmap = heatmap.squeeze().cpu().numpy()
    
    return heatmap

def compute_shortest_path(heatmap, start_uv, end_uv):
    """
    Find the path from start_uv to end_uv on the heatmap using A* algorithm.
    Optimized: Downsamples heatmap for fast pathfinding, then scales path back.
    
    Args:
        heatmap: (H, W) numpy array, raw cosine similarity.
        start_uv: (u, v) tuple in original image coordinates (x, y).
        end_uv: (u, v) tuple in original image coordinates (x, y).
        
    Returns:
        path: List of (u, v) tuples in original coordinates.
    """
    orig_h, orig_w = heatmap.shape
    
    # Target grid size for A* (keep aspect ratio, max dim ~64 for speed)
    scale_factor = 64 / max(orig_h, orig_w)
    grid_h, grid_w = int(orig_h * scale_factor), int(orig_w * scale_factor)
    
    # Ensure minimum size
    grid_h, grid_w = max(10, grid_h), max(10, grid_w)
    
    # Resize heatmap
    # Mode 'reflect' handles boundaries, preserve_range keeps values
    small_map = resize(heatmap, (grid_h, grid_w), mode='reflect', anti_aliasing=True)
    
    # Scale coordinates
    start_u = int(start_uv[0] * (grid_w / orig_w))
    start_v = int(start_uv[1] * (grid_h / orig_h))
    end_u = int(end_uv[0] * (grid_w / orig_w))
    end_v = int(end_uv[1] * (grid_h / orig_h))
    
    # Check bounds
    start_u = min(max(0, start_u), grid_w - 1)
    start_v = min(max(0, start_v), grid_h - 1)
    end_u = min(max(0, end_u), grid_w - 1)
    end_v = min(max(0, end_v), grid_h - 1)
    
    # Normalize heatmap to 0-1 for cost calculation
    norm_map = (small_map + 1) / 2.0
    # Cost map: Low similarity = High cost
    # Using power to punish low similarity areas more severely
    cost_map = 1.0 - norm_map
    cost_map = cost_map ** 4 
    
    # A* Algorithm
    queue = [(0, 0, (start_u, start_v))]
    visited = set()
    came_from = {}
    g_score = {(start_u, start_v): 0}
    
    found = False
    final_node = None
    
    # Limit iterations to prevent infinite loops in disconnected maps
    max_iter = grid_w * grid_h * 4
    iter_count = 0
    
    while queue:
        iter_count += 1
        if iter_count > max_iter:
            break
            
        _, current_g, current_node = heapq.heappop(queue)
        
        if current_node == (end_u, end_v):
            found = True
            final_node = current_node
            break
        
        if current_node in visited:
            continue
        visited.add(current_node)
        
        cx, cy = current_node
        
        # 8-connected neighbors
        neighbors = [
            (cx+1, cy), (cx-1, cy), (cx, cy+1), (cx, cy-1),
            (cx+1, cy+1), (cx-1, cy-1), (cx+1, cy-1), (cx-1, cy+1)
        ]
        
        for nx, ny in neighbors:
            if 0 <= nx < grid_w and 0 <= ny < grid_h:
                dist = 1.414 if nx != cx and ny != cy else 1.0
                terrain_cost = cost_map[ny, nx]
                move_cost = dist * (1 + terrain_cost * 20) 
                
                tentative_g = current_g + move_cost
                
                if (nx, ny) not in g_score or tentative_g < g_score[(nx, ny)]:
                    came_from[(nx, ny)] = current_node
                    g_score[(nx, ny)] = tentative_g
                    h_score = ((nx - end_u)**2 + (ny - end_v)**2)**0.5
                    f_score = tentative_g + h_score
                    heapq.heappush(queue, (f_score, tentative_g, (nx, ny)))
    
    if found and final_node:
        # Reconstruct path
        path = []
        curr = final_node
        while curr in came_from:
            path.append(curr)
            curr = came_from[curr]
        path.append((start_u, start_v))
        path = path[::-1]
        
        # Scale path back to original coordinates
        orig_path = []
        for pu, pv in path:
            ox = int(pu * (orig_w / grid_w))
            oy = int(pv * (orig_h / grid_h))
            orig_path.append((ox, oy))
        
        # Ensure exact start/end match
        orig_path[0] = start_uv
        orig_path[-1] = end_uv
        
        return orig_path
        
    return None
