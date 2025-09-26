# predict.py
import torch
from torchvision import transforms, models
from PIL import Image
import json
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

app = FastAPI()

# Device setup
device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available()
                      else "cpu")

# Load class mapping
with open("saved_models/class_to_idx.json", "r") as f:
    class_to_idx = json.load(f)
idx_to_class = {v: k for k, v in class_to_idx.items()}

# Build the model
num_classes = len(class_to_idx)
model = models.mobilenet_v2(pretrained=False)
in_f = model.classifier[1].in_features
model.classifier[1] = torch.nn.Linear(in_f, num_classes)

# Load trained weights
model.load_state_dict(torch.load("saved_models/best_model.pth", map_location=device))
model.to(device)
model.eval()

# Preprocessing (must match training)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@app.post("/predict_image/")
async def predict_image(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
        class_name = idx_to_class[predicted.item()]

    return JSONResponse(content={
        "prediction": class_name,
        "confidence": float(confidence.item())
    })
