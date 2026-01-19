from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
import json
import os
import time
from datetime import datetime

# =================================================
# PATH SETUP (ABSOLUTE & SAFE)
# =================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# =================================================
# LOAD TFLITE MODEL
# =================================================
interpreter = tf.lite.Interpreter(
    model_path=os.path.join(MODEL_DIR, "category_predictor.tflite")
)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

INPUT_INDEX = {
    d["name"].split(":")[0]: d["index"]
    for d in input_details
}

print("TFLite input mapping:", INPUT_INDEX)

# =================================================
# LOAD SCALER
# =================================================
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

# =================================================
# LOAD CATEGORY LABELS (1–10)
# =================================================
with open(os.path.join(MODEL_DIR, "label_to_name.json"), "r", encoding="utf-8") as f:
    LABEL_TO_NAME = json.load(f)

# =================================================
# LOAD PAYMENT METHODS (CSV ID starts from 1 → convert to 0)
# =================================================
payment_df = pd.read_csv(os.path.join(MODEL_DIR, "payment_methods.csv"))

PAYMENT_MAP = dict(
    zip(
        payment_df["type"].astype(str).str.strip().str.lower(),
        payment_df["id"].astype(int) - 1
    )
)

# =================================================
# LOAD TEXT VOCAB & VECTORIZE
# =================================================
with open(os.path.join(MODEL_DIR, "text_vocab.json"), "r", encoding="utf-8") as f:
    vocab = json.load(f)

text_vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=len(vocab),
    output_mode="int",
    output_sequence_length=10,
    vocabulary=vocab
)

# =================================================
# FASTAPI APP
# =================================================
app = FastAPI(title="Kharcha Meter – Category Predictor")

# =================================================
# REQUEST MODEL
# =================================================
class PredictRequest(BaseModel):
    title: str
    amount: float
    payment_method: str
    datetime: str


# =================================================
# CORE PREDICTION LOGIC (SHARED)
# =================================================
def predict_core(title, amount, payment_method, datetime_str):
    # ---- Payment ----
    pm_key = payment_method.strip().lower()
    if pm_key not in PAYMENT_MAP:
        return {"error": "Unknown payment method"}

    payment_id = PAYMENT_MAP[pm_key]

    # ---- Datetime features ----
    dt = datetime.fromisoformat(datetime_str)

    numeric_raw = np.array([[
        float(amount),
        float(dt.hour),
        float(dt.day),
        float(dt.month),
        float(dt.weekday())
    ]], dtype=np.float32)

    numeric_input = scaler.transform(numeric_raw)

    # ---- Text → Tokens ----
    title_tokens = text_vectorizer(
        [title.lower()]
    ).numpy().astype("int32")

    # ---- Set tensors ----
    interpreter.set_tensor(
        INPUT_INDEX["serving_default_title_tokens"],
        title_tokens
    )
    interpreter.set_tensor(
        INPUT_INDEX["serving_default_payment"],
        np.array([[payment_id]], dtype=np.int32)
    )
    interpreter.set_tensor(
        INPUT_INDEX["serving_default_numeric"],
        numeric_input
    )

    # ---- Inference ----
    interpreter.invoke()
    probs = interpreter.get_tensor(output_details[0]["index"])[0]

    pred_idx = int(np.argmax(probs))

    return {
         LABEL_TO_NAME[str(pred_idx + 1)]
    }


# =================================================
# REST ENDPOINT (FINAL SUBMIT)
# =================================================
@app.post("/predict")
def predict(req: PredictRequest):
    return predict_core(
        req.title,
        req.amount,
        req.payment_method,
        req.datetime
    )


# =================================================
# WEBSOCKET WITH SERVER-SIDE DEBOUNCE
# =================================================
@app.websocket("/ws/suggest")
async def websocket_suggest(ws: WebSocket):
    await ws.accept()

    last_processed_time = 0.0
    DEBOUNCE_SECONDS = 0.35   # debounce window

    try:
        while True:
            data = await ws.receive_json()
            now = time.time()

            # ---- DEBOUNCE CHECK ----
            if now - last_processed_time < DEBOUNCE_SECONDS:
                continue  # ignore rapid messages

            last_processed_time = now

            result = predict_core(
                title=data.get("title", ""),
                amount=data.get("amount", 0.0),
                payment_method=data.get("payment_method", "cash"),
                datetime_str=data.get(
                    "datetime",
                    datetime.now().isoformat(sep=" ", timespec="seconds")
                )
            )

            await ws.send_json(result)

    except WebSocketDisconnect:
        print("WebSocket client disconnected")
