# ============================================
# Step 1: Install Required Libraries
# ============================================

!pip install -q transformers torch pillow
# ============================================
# Step 2: Import Required Libraries
# ============================================

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from google.colab import files
import torch
# ============================================
# Step 3: Load CLIP Model and Processor
# ============================================

model_name = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

print("CLIP model loaded successfully!")
# ============================================
# Step 4: Upload an Image
# ============================================

uploaded = files.upload()

image_path = list(uploaded.keys())[0]
image = Image.open(image_path).convert("RGB")

image
# ============================================
# Step 5: Define Labels
# ============================================

labels = [
    "a cat",
    "a dog",
    "a horse",
    "a lion",
    "a tiger",
    "a bird",
    "a car",
    "a bicycle",
    "a person",
    "an airplane",
    "a kangaroo"
]# ============================================
# Step 6: Preprocess Image and Labels
# ============================================

inputs = processor(
    text=labels,
    images=image,
    return_tensors="pt",
    padding=True
)
# ============================================
# Step 7: Perform Prediction
# ============================================

with torch.no_grad():
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)
  # ============================================
# Step 8: Display Prediction Probabilities
# ============================================

print("Prediction Probabilities:\n")

for label, prob in zip(labels, probs[0]):
    print(f"{label}: {prob.item() * 100:.2f}%")
  # ============================================
# Step 9: Display Predicted Class
# ============================================

predicted_index = probs.argmax().item()

print("\nPredicted Class:", labels[predicted_index])
