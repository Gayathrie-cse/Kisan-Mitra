from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image
import torch, json, tempfile, os, threading, logging
from torchvision import models, transforms
from openai import AzureOpenAI
import speech_recognition as sr
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO


# ----------------- CONFIG -----------------
AZURE_OPENAI_ENDPOINT = "https://gayat-mfx51bjl-eastus2.cognitiveservices.azure.com/"
AZURE_OPENAI_KEY = "u1MU0aWXgLW9FGhYkHNj29tSRk0vP0CL9VszlEF1iF1PICYEYZ0vJQQJ99BIACHYHv6XJ3w3AAAAACOGjBw8"
DEPLOYMENT_NAME = "Kisan-mitra"
API_VERSION = "2024-12-01-preview"

app = FastAPI(title="Kisan Mitra API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = AzureOpenAI(
    api_key=AZURE_OPENAI_KEY,
    api_version=API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
)

device = torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else torch.device("cpu")
logging.info(f"Using device: {device}")

# Load model
model = models.mobilenet_v2(pretrained=False)
num_classes = 42
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(torch.load("saved_models/best_model.pth", map_location=device))
model.eval()
model.to(device)

with open("saved_models/class_to_idx.json") as f:
    class_to_idx = json.load(f)
idx_to_class = {v: k for k, v in class_to_idx.items()}

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def preprocess_image_from_pil(image: Image.Image):
    return transform(image).unsqueeze(0)

# Non-blocking TTS
def synthesize_speech(text, audio_path):
    import pyttsx3
    engine = pyttsx3.init()
    engine.save_to_file(text, audio_path)
    engine.runAndWait()
    engine.stop()

@app.post("/predict_image")
async def predict_image(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file).convert("RGB")
        tensor = preprocess_image_from_pil(image).to(device)
        with torch.no_grad():
            outputs = model(tensor)
            _, predicted = torch.max(outputs, 1)
            class_name = idx_to_class[predicted.item()]
        return JSONResponse(content={"prediction": class_name})
    except Exception as e:
        logging.error(f"predict_image error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/query_text")
async def query_text(farmer_query: str = Form(...)):
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful plant disease expert."},
                {"role": "user", "content": farmer_query}
            ]
        )
        return {"answer": response.choices[0].message.content}
    except Exception as e:
        logging.error(f"query_text error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/query_voice")
async def query_voice(file: UploadFile = File(...)):
    try:
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        audio_bytes = await file.read()
        temp_audio.write(audio_bytes)
        temp_audio.close()

        r = sr.Recognizer()
        with sr.AudioFile(temp_audio.name) as source:
            audio_data = r.record(source)
            try:
                text = r.recognize_google(audio_data)
            except sr.UnknownValueError:
                os.unlink(temp_audio.name)
                return JSONResponse({"error": "Could not understand audio"}, status_code=400)
            except sr.RequestError as e:
                os.unlink(temp_audio.name)
                return JSONResponse({"error": f"Speech recognition error: {e}"}, status_code=500)

        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful plant disease expert."},
                {"role": "user", "content": text}
            ]
        )
        answer = response.choices[0].message.content

        audio_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name

        # Run TTS synchronously because we wait/send response after
        synthesize_speech(answer, audio_path)

        os.unlink(temp_audio.name)
        return FileResponse(audio_path, media_type="audio/mpeg", filename="response.mp3", background=None)
    except Exception as e:
        logging.error(f"query_voice error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/predict_combined")
async def predict_combined(file: UploadFile = File(...)):
    try:
        contents = await file.read()  # Read file bytes once
        image = Image.open(BytesIO(contents)).convert("RGB")  # Open from byte stream
        tensor = preprocess_image_from_pil(image).to(device)
        with torch.no_grad():
            outputs = model(tensor)
            _, predicted = torch.max(outputs, 1)
            class_name = idx_to_class[predicted.item()]

        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful plant disease expert."},
                {"role": "user", "content": f"The crop has {class_name}. Give simple instructions to the farmer."}
            ]
        )
        advice = response.choices[0].message.content

        return JSONResponse({"prediction": class_name, "advice": advice})
    except Exception as e:
        logging.error(f"predict_combined error: {e}")