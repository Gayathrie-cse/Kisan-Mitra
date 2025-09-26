# evaluate.py
import torch
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
import json
from pathlib import Path

def get_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def build_model(arch, num_classes):
    if arch == "mobilenetv2":
        model = models.mobilenet_v2(pretrained=True)
        in_f = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_f, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(pretrained=True)
        in_f = model.fc.in_features
        model.fc = torch.nn.Linear(in_f, num_classes)
    else:
        raise ValueError("arch must be mobilenetv2 or resnet18")
    return model

def evaluate(model_path, data_dir, batch_size=32, device=None, arch="mobilenetv2"):
    device = device or get_device()
    data_dir = Path(data_dir)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    dataset = datasets.ImageFolder(data_dir / "test", transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    num_classes = len(dataset.classes)
    model = build_model(arch, num_classes)
    
    # Load checkpoint safely, ignoring classifier mismatch
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint
    model_state = model.state_dict()
    # Copy weights for matching keys
    for k in state_dict.keys():
        if k in model_state and state_dict[k].shape == model_state[k].shape:
            model_state[k] = state_dict[k]
    model.load_state_dict(model_state)
    
    model.to(device)
    model.eval()

    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    acc = correct / total
    print(f"Test Accuracy: {acc:.4f}")
    return acc

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--arch", default="mobilenetv2")
    args = parser.parse_args()
    
    device = get_device()
    evaluate(args.model, args.data, args.batch_size, device, args.arch)
