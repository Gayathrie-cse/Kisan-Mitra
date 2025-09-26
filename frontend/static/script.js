const BACKEND_URL = "http://127.0.0.1:5001"; // Point to Flask server, not directly FastAPI
const responseBox = document.getElementById("responseBox");
const audioBox = document.getElementById("audioBox");

// ----------------- HANDLE RESPONSES -----------------
async function handleResponse(response) {
    audioBox.innerHTML = ""; // clear previous audio

    if (!response.ok) { // Handle HTTP errors
        const error = await response.text();
        responseBox.innerHTML = `<p style="color:red;">❌ Error: ${error}</p>`;
        return;
    }

    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("audio")) {
        const blob = await response.blob();
        const audioURL = URL.createObjectURL(blob);

        // Extract headers for /predict_combined
        const prediction = response.headers.get("X-Prediction");
        const advice = response.headers.get("X-Advice");

        if (prediction && advice) {
            responseBox.innerHTML = `
                <p><b>Prediction:</b> ${prediction}</p>
                <p><b>Advice:</b> ${advice}</p>
            `;
        } else {
            responseBox.innerHTML = `<p>🔊 Playing audio response...</p>`;
        }

        // Show audio controls and autoplay
        const audioElem = document.createElement("audio");
        audioElem.src = audioURL;
        audioElem.controls = true;
        audioElem.autoplay = true;
        audioBox.appendChild(audioElem);
        return;
    }

    const result = await response.json();
    audioBox.innerHTML = "";

    if (result.error) {
        responseBox.innerHTML = `<p style="color:red;">❌ ${result.error}</p>`;
    } else if (result.answer) {
        responseBox.innerHTML = `<p><b>Answer:</b> ${result.answer}</p>`;
    } else if (result.prediction && result.advice) {
        responseBox.innerHTML = `
            <p><b>Prediction:</b> ${result.prediction}</p>
            <p><b>Advice:</b> ${result.advice}</p>
        `;
    } else if (result.prediction) {
        responseBox.innerHTML = `<p><b>Prediction:</b> ${result.prediction}</p>`;
    } else {
        responseBox.innerHTML = `<pre>${JSON.stringify(result, null, 2)}</pre>`;
    }
}

// ----------------- CAMERA -----------------
const cameraModal = document.getElementById("cameraModal");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
let stream;

document.getElementById("cameraBtn").addEventListener("click", async () => {
    cameraModal.style.display = "flex";
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
    } catch (err) {
        alert("Could not access the camera: " + err.message);
        cameraModal.style.display = "none";
    }
});

document.getElementById("closeCameraBtn").addEventListener("click", () => {
    stopStream();
    cameraModal.style.display = "none";
});

document.getElementById("captureBtn").addEventListener("click", async () => {
    if (!stream) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(async (blob) => {
        if (!blob) {
            alert("Failed to capture image.");
            return;
        }
        let formData = new FormData();
        formData.append("file", blob, "photo.jpg");
        responseBox.innerHTML = `<p>Uploading image for prediction...</p>`;
        const response = await fetch(`${BACKEND_URL}/predict_image`, { method: "POST", body: formData });
        await handleResponse(response);
    }, "image/jpeg");

    stopStream();
    cameraModal.style.display = "none";
});

function stopStream() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
}

// ----------------- GALLERY -----------------
document.getElementById("galleryBtn").addEventListener("click", () => {
    document.getElementById("galleryInput").click();
});

document.getElementById("galleryInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (file) {
        let formData = new FormData();
        formData.append("file", file);
        responseBox.innerHTML = `<p>Uploading image for prediction...</p>`;
        const response = await fetch(`${BACKEND_URL}/predict_combined`, { method: "POST", body: formData });
        await handleResponse(response);
        e.target.value = ""; // reset file input for re-upload
    }
});

// ----------------- VOICE -----------------
document.getElementById("micBtn").addEventListener("click", async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("Your browser does not support voice recording.");
        return;
    }

    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
        alert("Could not access the microphone: " + err.message);
        return;
    }

    // Attempt to use the best supported mimeType for recording (prefer WAV or webm/opus fallback)
    const mimeTypes = [
        'audio/wav',
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus'
    ];

    let mediaRecorder = null;
    for (const mimeType of mimeTypes) {
        if (MediaRecorder.isTypeSupported(mimeType)) {
            mediaRecorder = new MediaRecorder(stream, { mimeType });
            break;
        }
    }
    if (!mediaRecorder) {
        alert("No supported audio MIME type found for recording.");
        stream.getTracks().forEach(t => t.stop());
        return;
    }

    let chunks = [];
    mediaRecorder.ondataavailable = (e) => chunks.push(e.data);

    mediaRecorder.onstop = async () => {
        const blob = new Blob(chunks, { type: mediaRecorder.mimeType });
        let filename = "query";
        if (mediaRecorder.mimeType.includes("wav")) filename += ".wav";
        else if (mediaRecorder.mimeType.includes("webm")) filename += ".webm";
        else if (mediaRecorder.mimeType.includes("ogg")) filename += ".ogg";
        else filename += ".wav"; // fallback

        let formData = new FormData();
        formData.append("file", blob, filename);

        responseBox.innerHTML = `<p>Sending voice query for processing...</p>`;
        const response = await fetch(`${BACKEND_URL}/query_voice`, { method: "POST", body: formData });
        await handleResponse(response);

        stream.getTracks().forEach(t => t.stop());
    };

    mediaRecorder.start();
    responseBox.innerHTML = `<p>🎤 Recording... Speak now</p>`;
    setTimeout(() => {
        mediaRecorder.stop();
        responseBox.innerHTML = `<p>Processing voice query...</p>`;
    }, 5000); // 5 seconds recording
});

// ----------------- TEXT -----------------
document.getElementById("textBtn").addEventListener("click", () => {
    const textBox = document.getElementById("textBox");
    textBox.style.display = "block";
    document.getElementById("sendTextBtn").style.display = "inline-block";
    textBox.focus();
});

document.getElementById("sendTextBtn").addEventListener("click", async () => {
    const text = document.getElementById("textBox").value.trim();
    if (!text) {
        alert("Please enter a query");
        return;
    }
    let formData = new FormData();
    formData.append("farmer_query", text);
    responseBox.innerHTML = `<p>Sending text query...</p>`;
    const response = await fetch(`${BACKEND_URL}/query_text`, { method: "POST", body: formData });
    await handleResponse(response);
});
