import torch
from PIL import Image
from torchvision import transforms
from model import SkinCancerModel

print("Starting prediction...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = SkinCancerModel()
model.load_state_dict(torch.load("saved_models/skin_model.pth", map_location=device))
model.to(device)
model.eval()

print("Model loaded.")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

image_path = "sample.jpg"

print("Loading image:", image_path)

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

print("Running prediction...")

with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)
    confidence, prediction = torch.max(probabilities, 1)

classes = {
    0: "Benign",
    1: "Malignant"
}

print("\nPrediction:", classes[prediction.item()])
print(f"Confidence: {confidence.item()*100:.2f}%")