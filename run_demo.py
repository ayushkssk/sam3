import torch
import os
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

def run_demo():
    print("Initializing SAM 3 model...")
    try:
        model = build_sam3_image_model()
        processor = Sam3Processor(model)
        print("Model initialized successfully.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Failed to initialize model: {e}")
        return

    image_path = "assets/sa_co_dataset.jpg"
    if not os.path.exists(image_path):
        print(f"Image not found at {image_path}")
        return

    print(f"Loading image from {image_path}...")
    try:
        image = Image.open(image_path)
        inference_state = processor.set_image(image)
        print("Image loaded and processed.")
    except Exception as e:
        print(f"Failed to process image: {e}")
        return

    prompt = "object" # Generic prompt to find something
    print(f"Running inference with prompt: '{prompt}'...")
    try:
        output = processor.set_text_prompt(state=inference_state, prompt=prompt)
        masks = output["masks"]
        scores = output["scores"]
        print(f"Inference complete. Found {len(masks)} masks.")
        print(f"Top score: {scores.max().item() if len(scores) > 0 else 'N/A'}")
    except Exception as e:
        print(f"Inference failed: {e}")
        return

if __name__ == "__main__":
    run_demo()
