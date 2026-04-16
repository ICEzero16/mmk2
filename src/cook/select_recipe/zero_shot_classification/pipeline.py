from transformers import pipeline
from PIL import Image

ckpt = "google/siglip2-base-patch16-224"
classifier = pipeline(
    task="zero-shot-image-classification",
    model=ckpt
)

image = Image.open("ginger.jpg").convert("RGB")

candidate_labels = [
    "green pepper",
    "red pepper",
    "garlic",
    "ginger",
    "potato"
]

outputs = classifier(image, candidate_labels=candidate_labels)
for x in outputs:
    print(x)