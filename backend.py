from fastapi import FastAPI, UploadFile, File
import os
import uuid
import whisper

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

model = whisper.load_model("small")

@app.get("/")
def home():
    return {"message": "AI Running"}

@app.post("/transcribe_srt")
async def transcribe_srt(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    path = f"{UPLOAD_DIR}/{file_id}.mp3"

    with open(path, "wb") as f:
        f.write(await file.read())

    result = model.transcribe(path)

    srt = ""
    for i, seg in enumerate(result["segments"], 1):
        srt += f"{i}\n{int(seg['start'])} --> {int(seg['end'])}\n{seg['text']}\n\n"

    return {"srt": srt}
