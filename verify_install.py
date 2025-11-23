import torch
try:
    import sam3
    print("SAM 3 imported successfully!")
except ImportError as e:
    print(f"Failed to import SAM 3: {e}")

print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
else:
    print("Using CPU")

try:
    from sam3.model_builder import build_sam3_image_model
    print("Successfully imported build_sam3_image_model")
except ImportError as e:
    print(f"Failed to import model builder: {e}")
