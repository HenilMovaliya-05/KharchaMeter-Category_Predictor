# # from fastapi import FastAPI
# # from pydantic import BaseModel
# # import os
# # import numpy as np
# # import pandas as pd
# # import json
# # import tensorflow as tf
# # import torch
# # from transformers import AutoTokenizer, AutoModel
# # from datetime import datetime

# # # -----------------------------
# # # Base directory (IMPORTANT)
# # # -----------------------------
# # BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# # MODEL_DIR = os.path.join(BASE_DIR, "model")

# # # -----------------------------
# # # Load TFLite model
# # # -----------------------------
# # TFLITE_PATH = os.path.join(MODEL_DIR, "category_predictor.tflite")

# # if not os.path.exists(TFLITE_PATH):
# #     raise FileNotFoundError(f"TFLite model not found at {TFLITE_PATH}")

# # interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
# # interpreter.allocate_tensors()



# # input_details = interpreter.get_input_details()
# # # Build input name → index map (CRITICAL)
# # INPUT_INDEX = {
# #     d["name"].split(":")[0]: d["index"]
# #     for d in input_details
# # }

# # print("TFLite input mapping:", INPUT_INDEX)


# # output_details = interpreter.get_output_details()
# # # print("TFLite input details:", input_details)
# # # INPUT_DIM = input_details[0]["shape"][1]
# # # print("TFLite expects INPUT_DIM =", INPUT_DIM)
# # # -----------------------------
# # # Load label mapping (FIXED)
# # # -----------------------------
# # LABEL_PATH = os.path.join(MODEL_DIR, "label_to_name.json")

# # if not os.path.exists(LABEL_PATH):
# #     raise FileNotFoundError(f"label_to_name.json not found at {LABEL_PATH}")

# # with open(LABEL_PATH, "r", encoding="utf-8") as f:
# #     LABEL_TO_NAME = json.load(f)

# # # -----------------------------
# # # Load payment methods (FIXED)
# # # -----------------------------
# # PAYMENT_PATH = os.path.join(MODEL_DIR, "payment_methods.csv")

# # if not os.path.exists(PAYMENT_PATH):
# #     raise FileNotFoundError(f"payment_methods.csv not found at {PAYMENT_PATH}")

# # payment_df = pd.read_csv(PAYMENT_PATH)
# # PAYMENT_MAP = {
# #     "salary": 1,
# #     "credit_card": 2,
# #     "savings": 3,
# #     "cash": 4,
# # }

# # # -------------------------------
# # # Load MiniLM (pure transformers)
# # # -------------------------------
# # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# # MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# # tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# # encoder = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
# # encoder.eval()

# # def embed_text(text: str) -> np.ndarray:
# #     tokens = tokenizer(
# #         text,
# #         padding=True,
# #         truncation=True,
# #         max_length=128,
# #         return_tensors="pt"
# #     )
# #     tokens = {k: v.to(DEVICE) for k, v in tokens.items()}

# #     with torch.no_grad():
# #         out = encoder(**tokens)

# #     last = out.last_hidden_state
# #     mask = tokens["attention_mask"].unsqueeze(-1).float()
# #     summed = (last * mask).sum(1)
# #     counts = mask.sum(1).clamp(min=1e-9)
# #     emb = (summed / counts).cpu().numpy()

# #     return emb[0]  # (384,)

# # # -------------------------------
# # # FastAPI app
# # # -------------------------------
# # app = FastAPI(title="Transaction Category Predictor")

# # class PredictRequest(BaseModel):
# #     title: str
# #     amount: float
# #     payment_method: str
# #     datetime: str   # "2025-02-10 18:45:00"

# # @app.post("/predict")
# # def predict(req: PredictRequest):
# #     try:
# #         # -----------------------------
# #         # Payment method → ID
# #         # -----------------------------
# #         pm_key = req.payment_method.strip().lower()
# #         if pm_key not in PAYMENT_MAP:
# #             return {"error": f"Unknown payment method: {req.payment_method}"}
# #         payment_id = PAYMENT_MAP[pm_key]

# #         # -----------------------------
# #         # Datetime features
# #         # -----------------------------
# #         dt = datetime.fromisoformat(req.datetime)
# #         weekday = dt.weekday()
# #         month = dt.month
# #         hour = dt.hour
# #         is_weekend = int(weekday >= 5)

# #         # -----------------------------
# #         # Prepare inputs (MATCH SIGNATURE)
# #         # -----------------------------
# #         payment_input = np.array([[payment_id]], dtype=np.int32)

# #         numeric_input = np.array([[
# #             float(req.amount),
# #             float(weekday),
# #             float(month),
# #             float(hour),
# #             float(is_weekend)
# #         ]], dtype=np.float32)

# #         title_input = np.array([[req.title.encode("utf-8")]], dtype=np.bytes_)

# #         # -----------------------------
# #         # Set tensors BY NAME (FIX)
# #         # -----------------------------
# #         interpreter.set_tensor(
# #             INPUT_INDEX["serving_default_title"],
# #             title_input
# #         )
# #         interpreter.set_tensor(
# #             INPUT_INDEX["serving_default_payment"],
# #             payment_input
# #         )
# #         interpreter.set_tensor(
# #             INPUT_INDEX["serving_default_numeric"],
# #             numeric_input
# #         )
        

# #         # -----------------------------
# #         # Run inference
# #         # -----------------------------
# #         interpreter.invoke()
# #         probs = interpreter.get_tensor(output_details[0]["index"])[0]

# #         # -----------------------------
# #         # Decode prediction
# #         # -----------------------------
# #         pred_idx = int(np.argmax(probs))
# #         confidence = float(probs[pred_idx])
# #         category = LABEL_TO_NAME[str(pred_idx)]

# #         return {
# #             "category": category,
# #             "confidence": round(confidence, 4)
# #         }

# #     except Exception as e:
# #         # 🔥 CRITICAL: expose real error
# #         return {
# #             "error": "Internal prediction error",
# #             "details": str(e)
# #         }



# from fastapi import FastAPI
# from pydantic import BaseModel
# import os
# import json
# import numpy as np
# import pandas as pd
# import tensorflow as tf
# import joblib
# from datetime import datetime


# # -----------------------------
# # Base directory(for Easy use)
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODEL_DIR = os.path.join(BASE_DIR, "model")


# # -----------------------------
# # Load TFLite model
# TFLITE_PATH = os.path.join(MODEL_DIR, "category_predictor.tflite")
# if not os.path.exists(TFLITE_PATH):
#     raise FileNotFoundError(f"TFLite model not found at {TFLITE_PATH}")

# interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
# interpreter.allocate_tensors()

# input_details = interpreter.get_input_details()
# output_details = interpreter.get_output_details()

# # Build input-name → tensor-index map
# INPUT_INDEX = {
#     d["name"].split(":")[0]: d["index"]
#     for d in input_details
# }

# print("TFLite input mapping:", INPUT_INDEX)


# # -----------------------------
# # Load label mapping
# LABEL_PATH = os.path.join(MODEL_DIR, "label_to_name.json")
# if not os.path.exists(LABEL_PATH):
#     raise FileNotFoundError("label_to_name.json not found")

# with open(LABEL_PATH, "r", encoding="utf-8") as f:
#     LABEL_TO_NAME = json.load(f)

# # -----------------------------
# # Load payment methods
# PAYMENT_PATH = os.path.join(MODEL_DIR, "payment_methods.csv")
# if not os.path.exists(PAYMENT_PATH):
#     raise FileNotFoundError("payment_methods.csv not found")

# payment_df = pd.read_csv(PAYMENT_PATH)
# PAYMENT_MAP = dict(
#     zip(
#         payment_df["type"].str.lower(),
#         payment_df["id"].astype(int) - 1
#     )
# )

# # -----------------------------
# # Load StandardScaler
# SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
# if not os.path.exists(SCALER_PATH):
#     raise FileNotFoundError("scaler.pkl not found")

# scaler = joblib.load(SCALER_PATH)

# VOCAB_PATH = os.path.join(MODEL_DIR, "text_vocab.json")

# with open(VOCAB_PATH, "r", encoding="utf-8") as f:
#     vocab = json.load(f)

# print("✅ Loaded text vocabulary, size =", len(vocab))

# # Rebuild vectorizer (exact same config as training)
# text_vectorizer = tf.keras.layers.TextVectorization(
#     max_tokens=len(vocab),
#     output_mode="int",
#     output_sequence_length=10,
#     vocabulary=vocab
# )

# # -----------------------------
# # FastAPI app
# app = FastAPI(title="Transaction Category Predictor")

# print("Available payment methods:", PAYMENT_MAP)

# class PredictRequest(BaseModel):
#     title: str
#     amount: float
#     payment_method: str
#     datetime: str   # "2025-02-10 18:45:00"


# @app.post("/predict")
# def predict(req: PredictRequest):
#     try:
        
#         pm_key = req.payment_method.strip().lower()
#         if pm_key not in PAYMENT_MAP:
#             return {"error": f"Unknown payment method: {req.payment_method}"}

#         payment_id = int(PAYMENT_MAP[pm_key])

#         dt = datetime.fromisoformat(req.datetime)

#         numeric_raw = np.array([[
#             float(req.amount),    
#             float(dt.hour),       
#             float(dt.day),         
#             float(dt.month),       
#             float(dt.weekday())    
#         ]], dtype=np.float32)

#         numeric_input = scaler.transform(numeric_raw)

#         # -----------------------------
#         # TEXT → INTEGER TOKENS (CRITICAL)
#         # -----------------------------
#         clean_title = req.title.lower()

#         title_tokens = text_vectorizer(
#             [clean_title]
#         ).numpy().astype("int32")  # shape: (1, 10)

#         interpreter.set_tensor(
#             INPUT_INDEX["serving_default_title_tokens"],
#             title_tokens
#         )

#         interpreter.set_tensor(
#             INPUT_INDEX["serving_default_payment"],
#             np.array([[payment_id]], dtype=np.int32)
#         )

#         interpreter.set_tensor(
#             INPUT_INDEX["serving_default_numeric"],
#             numeric_input
#         )

#         # -----------------------------
#         # RUN INFERENCE
#         interpreter.invoke()

#         probs = interpreter.get_tensor(
#             output_details[0]["index"]
#         )[0]

#         # -----------------------------
#         # 6. DECODE OUTPUT (0–9 → 1–10)
#         pred_idx = int(np.argmax(probs))
#         category_id = str(pred_idx + 1)

#         return {
#             "category": LABEL_TO_NAME[category_id]
#         }

#     except Exception as e:
#         return {
#             "error": "Internal prediction error",
#             "details": str(e)
#         }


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
        "category": LABEL_TO_NAME[str(pred_idx + 1)]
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
