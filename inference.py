"""
inference.py – Load trained EfficientNet-B4 and classify a single MRI image.
Usage:
    python inference.py --image path/to/mri.jpg --weights outputs/efficientnet_b4_best.pth
"""

import argparse
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import numpy as np

CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

def load_model(weights_path, device):
    model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=4)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model

def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)

def predict(model, tensor, device):
    with torch.no_grad():
        out = model(tensor.to(device))
        probs = F.softmax(out, dim=1).cpu().numpy()[0]
    pred_idx = np.argmax(probs)
    return CLASSES[pred_idx], probs

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",   required=True, help="Path to MRI image")
    parser.add_argument("--weights", default="outputs/efficientnet_b4_best.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(args.weights, device)
    tensor = preprocess(args.image)
    cls, probs = predict(model, tensor, device)

    print(f"\nPrediction: {cls}")
    print("Class probabilities:")
    for c, p in zip(CLASSES, probs):
        bar = "█" * int(p * 30)
        print(f"  {c:<15} {p:.4f}  {bar}")
