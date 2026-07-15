from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import base64
from ultralytics import YOLO
import os
import sqlite3
from datetime import datetime

app = FastAPI(title="BioGuard API")

# Allow our HTML frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "logs.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            is_threat INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

# Initialize DB on start
init_db()

# Load your custom YOLO model
MODEL_PATH = "weights/best.pt"
if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH)
else:
    model = None
    print("WARNING: Model not found in weights/best.pt")

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    if not model:
        return JSONResponse(status_code=500, content={"error": "Model not loaded"})

    # 1. Read the uploaded image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 2. Run YOLO Inference (60% confidence)
    results = model.predict(source=img, conf=0.60)
    
    # 3. Extract Threat Data & Save to SQLite
    alerts = []
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if len(results[0].boxes) == 0:
        cursor.execute(
            "INSERT INTO logs (title, description, is_threat, timestamp) VALUES (?, ?, ?, ?)",
            ("Clear Field", "No significant movement or biological presence detected.", 0, timestamp)
        )
    else:
        for box in results[0].boxes:
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            alerts.append({
                "class": cls_name,
                "confidence": conf
            })
            
            is_threat = 1 if cls_name in ["Fox", "Eagle", "Wild_Boar", "Dog"] else 0
            conf_percent = f"{conf * 100:.1f}"
            if is_threat:
                title = f"Predator Alert: {cls_name}"
                description = f"Intrusion detected in monitoring zone. AI Confidence: ${conf_percent}%"
            else:
                title = f"Livestock: {cls_name}"
                description = f"Normal grazing behavior tracked. AI Confidence: ${conf_percent}%"
            
            cursor.execute(
                "INSERT INTO logs (title, description, is_threat, timestamp) VALUES (?, ?, ?, ?)",
                (title, description, is_threat, timestamp)
            )
            
    conn.commit()
    conn.close()

    # 4. Draw boxes and convert back to image for the UI
    res_plotted = results[0].plot()
    _, buffer = cv2.imencode('.jpg', res_plotted)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    # 5. Send data to the frontend
    return {
        "alerts": alerts,
        "image": f"data:image/jpeg;base64,{img_base64}"
    }

@app.get("/logs")
async def get_logs():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, title, description, is_threat, timestamp FROM logs ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    
    logs = []
    for row in rows:
        logs.append({
            "id": row[0],
            "title": row[1],
            "description": row[2],
            "is_threat": bool(row[3]),
            "timestamp": row[4]
        })
    return logs

@app.delete("/logs")
async def delete_logs():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM logs")
    conn.commit()
    conn.close()
    return {"message": "All logs cleared successfully"}