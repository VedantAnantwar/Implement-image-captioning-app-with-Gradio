"""
Image Captioning Web Application using BLIP and Gradio

This application allows users to upload an image and generates
a descriptive caption using a pretrained BLIP model from Hugging Face.
"""

# ---------------------------
# Import Required Libraries
# ---------------------------

import gradio as gr                      # For building the web interface
import numpy as np                       # For handling image arrays
from PIL import Image                    # For image processing
from transformers import AutoProcessor, BlipForConditionalGeneration  # BLIP model components


# ----------------------------------------
# Load Pretrained BLIP Model and Processor
# ----------------------------------------

# AutoProcessor handles image preprocessing (resizing, normalization, tensor conversion)
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

# BLIP model for generating captions from images
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)


# ----------------------------------------
# Caption Generation Function
# ----------------------------------------

def caption_image(input_image: np.ndarray):
    """
    Generates a caption for the given image.

    Parameters:
    -----------
    input_image : np.ndarray
        Image received from Gradio interface as a NumPy array.

    Returns:
    --------
    str
        Generated caption describing the image.
    """

    # Convert NumPy array to PIL Image
    # Ensure image is in RGB format (required by BLIP model)
    raw_image = Image.fromarray(input_image).convert("RGB")

    # Preprocess the image and convert it into PyTorch tensors
    inputs = processor(images=raw_image, return_tensors="pt")

    # Generate caption tokens (max_length controls output length)
    outputs = model.generate(**inputs, max_length=50)

    # Decode token IDs to human-readable text
    caption = processor.decode(outputs[0], skip_special_tokens=True)

    return caption


# ----------------------------------------
# Build Gradio Interface
# ----------------------------------------

iface = gr.Interface(
    fn=caption_image,             # Function to execute when user uploads image
    inputs=gr.Image(),            # Image input component
    outputs="text",               # Output displayed as text
    title="Image Captioning",
    description="Upload an image to generate a caption using a pretrained BLIP model."
)


# ----------------------------------------
# Launch the Web Application
# ----------------------------------------

iface.launch()