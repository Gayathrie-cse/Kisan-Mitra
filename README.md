
🌱 Kisan Mitra

Kisan Mitra is a smart farmer-assistant web application that helps farmers by providing crop disease prediction, voice-based query support (multi-language), and instant agricultural solutions. The project integrates a FastAPI backend with a Flask/HTML-CSS-JS frontend to deliver a simple and user-friendly platform.

🚀 Features
	•	📸 Image-based Crop Disease Detection – Upload or capture plant images to predict diseases.
	•	🎙 Voice Assistant (STT + TTS) – Multi-language voice queries with speech-to-text and text-to-speech support.
	•	💬 Text Query Support – Farmers can ask queries in text and get instant solutions.
	•	📊 AI-powered Recommendations – Provides treatments, fertilizer suggestions, and preventive measures.
	•	🌍 Farmer-friendly Interface – Minimal design with icons for easy access.

🛠️ Tech Stack
	•	Frontend: HTML, CSS, JavaScript
	•	Backend: FastAPI, Flask
	•	ML/DL: PyTorch, Torchvision, PIL
	•	Other: Speech Recognition, Text-to-Speech (pyttsx3), REST APIs

⚙️ Installation & Setup
	1.	Clone the repo:

git clone https://github.com/your-username/kisan-mitra.git
cd kisan-mitra


	2.	Create & activate virtual environment:

python -m venv kisan_env
source kisan_env/bin/activate   # Mac/Linux
kisan_env\Scripts\activate      # Windows


	3.	Install dependencies:

pip install -r requirements.txt


	4.	Run the backend (FastAPI):

uvicorn kisan_mitra_api:app --reload --host 127.0.0.1 --port 8000


	5.	Run the frontend (Flask):

python app.py


	6.	Open in browser:

http://127.0.0.1:5000


🎯 Future Improvements
	•	📌 Mobile App Integration
	•	📌 Weather & Market Price Suggestions
	•	📌 Offline Voice Assistant Support
🤝 Contributing
Pull requests are welcome! For major changes, please open an issue first to discuss.
📜 License
This project is licensed under the MIT License.
