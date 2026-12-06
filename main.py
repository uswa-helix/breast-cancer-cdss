import base64
import io
import json
import os
import random
import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageEnhance
from pydantic import BaseModel

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

from symptom_triage import evaluate_symptoms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAMMO_TFLITE_PATH = os.path.join(BASE_DIR, "mammo_model.tflite")
HISTO_TFLITE_PATH = os.path.join(BASE_DIR, "histo_model.tflite")
CAM_WEIGHTS_PATH = os.path.join(BASE_DIR, "cam_weights.npz")
TEST_PATIENTS_DIR = os.path.join(BASE_DIR, "test_patients")
DB_PATH = os.path.join(BASE_DIR, "cases.db")

CLINICAL_THRESHOLD = 0.30

app = FastAPI(title="Tri-Modal Breast Cancer Clinical Decision Support System")

if os.path.exists(TEST_PATIENTS_DIR):
    app.mount("/test_patients", StaticFiles(directory=TEST_PATIENTS_DIR), name="test_patients")


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clinical_cases (
                case_id TEXT PRIMARY KEY,
                patient_name TEXT,
                status TEXT,
                created_at TEXT,
                updated_at TEXT,
                state_json TEXT
            )
            """
        )


init_db()

print("Loading lightweight TFLite models and Grad-CAM weights...")
mammo_interpreter = Interpreter(model_path=MAMMO_TFLITE_PATH)
mammo_interpreter.allocate_tensors()

histo_interpreter = Interpreter(model_path=HISTO_TFLITE_PATH)
histo_interpreter.allocate_tensors()

MAMMO_CAM_WEIGHTS = None
HISTO_CAM_WEIGHTS = None
if os.path.exists(CAM_WEIGHTS_PATH):
    with np.load(CAM_WEIGHTS_PATH) as cam_data:
        if "mammo_weights" in cam_data:
            MAMMO_CAM_WEIGHTS = cam_data["mammo_weights"].astype(np.float32)
        if "histo_weights" in cam_data:
            HISTO_CAM_WEIGHTS = cam_data["histo_weights"].astype(np.float32)
print("Models loaded successfully.")


class Stage1Request(BaseModel):
    age: int
    family_history: bool
    duration_weeks: int
    lump: bool
    nipple_changes: bool
    skin_changes: bool
    pain: bool
    size_change: bool


class CaseSaveRequest(BaseModel):
    case_id: str
    patient_name: Optional[str] = ""
    status: str
    state: dict


def pil_to_base64_png(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def apply_thermal_overlay(heatmap: np.ndarray, orig_rgb: Image.Image) -> str:
    w, h = orig_rgb.size
    hm_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    hm_resized = Image.fromarray(hm_uint8).resize((w, h), resample=Image.Resampling.BILINEAR)
    val = np.asarray(hm_resized, dtype=np.float32) / 255.0

    r = np.clip(1.5 - np.abs(4.0 * val - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * val - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * val - 1.0), 0.0, 1.0)
    jet_rgb = np.stack([r, g, b], axis=-1) * 255.0

    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    alpha = (0.14 + 0.48 * val)[..., np.newaxis]
    blended = np.clip((1.0 - alpha) * orig_arr + alpha * jet_rgb, 0.0, 255.0).astype(np.uint8)
    return pil_to_base64_png(Image.fromarray(blended))


def run_tflite_inference(
    interpreter, input_tensor: np.ndarray, cam_weights: Optional[np.ndarray] = None
) -> tuple[float, Optional[np.ndarray]]:
    in_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()

    interpreter.set_tensor(in_details[0]["index"], input_tensor.astype(np.float32))
    interpreter.invoke()

    conv_map = None
    pred_prob = 0.0

    for detail in out_details:
        arr = interpreter.get_tensor(detail["index"])
        if len(arr.shape) == 4:
            conv_map = arr[0]
        elif len(arr.shape) == 2:
            pred_prob = float(arr[0][0])

    heatmap = None
    if conv_map is not None:
        if cam_weights is not None and cam_weights.shape[0] == conv_map.shape[-1]:
            hm = np.maximum(np.sum(conv_map * cam_weights, axis=-1), 0.0)
            if float(np.max(hm)) == 0.0:
                hm = np.mean(np.maximum(conv_map, 0.0), axis=-1)
        else:
            hm = np.mean(np.maximum(conv_map, 0.0), axis=-1)

        max_val = float(np.max(hm))
        if max_val > 0.0:
            hm = hm / max_val
        heatmap = hm

    return pred_prob, heatmap


def apply_tta_augmentation(pil_img: Image.Image) -> Image.Image:
    aug = pil_img.copy()
    if random.random() < 0.5:
        aug = aug.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        aug = aug.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    angle = random.uniform(-36.0, 36.0)
    aug = aug.rotate(angle, resample=Image.Resampling.BILINEAR)
    aug = ImageEnhance.Contrast(aug).enhance(random.uniform(0.7, 1.3))
    aug = ImageEnhance.Brightness(aug).enhance(random.uniform(0.8, 1.2))
    return aug


def predict_mammogram_bytes(image_bytes: bytes) -> dict:
    raw_pil = Image.open(io.BytesIO(image_bytes)).convert("L").resize((300, 300), Image.Resampling.BILINEAR)
    orig_rgb = raw_pil.convert("RGB")

    gray_arr = np.asarray(raw_pil, dtype=np.float32)
    mean = float(np.mean(gray_arr))
    std = float(np.std(gray_arr))
    norm_gray = (gray_arr - mean) / (std + 1e-5)

    rgb_input = np.stack([norm_gray, norm_gray, norm_gray], axis=-1)[np.newaxis, ...]
    pred, heatmap = run_tflite_inference(mammo_interpreter, rgb_input, MAMMO_CAM_WEIGHTS)
    gradcam_b64 = apply_thermal_overlay(heatmap, orig_rgb) if heatmap is not None else None

    return {
        "probability": round(pred, 4),
        "original_b64": pil_to_base64_png(orig_rgb),
        "gradcam_b64": gradcam_b64,
    }


def predict_histopathology_tta_bytes(image_bytes: bytes, passes: int = 5) -> dict:
    orig_rgb = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)

    base_input = np.asarray(orig_rgb, dtype=np.float32)[np.newaxis, ...]
    _, heatmap = run_tflite_inference(histo_interpreter, base_input, HISTO_CAM_WEIGHTS)
    gradcam_b64 = apply_thermal_overlay(heatmap, orig_rgb) if heatmap is not None else None

    pass_probs = []
    for _ in range(passes):
        aug_img = apply_tta_augmentation(orig_rgb)
        aug_input = np.asarray(aug_img, dtype=np.float32)[np.newaxis, ...]
        p, _ = run_tflite_inference(histo_interpreter, aug_input)
        pass_probs.append(round(p, 4))

    mean_prob = round(float(np.mean(pass_probs)), 4)

    return {
        "probability": mean_prob,
        "tta_passes": pass_probs,
        "original_b64": pil_to_base64_png(orig_rgb),
        "gradcam_b64": gradcam_b64,
    }


@app.get("/")
def serve_dashboard():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/api/patients")
def list_virtual_patients():
    if not os.path.exists(TEST_PATIENTS_DIR):
        return {"patients": []}

    patients = []
    for folder in sorted(os.listdir(TEST_PATIENTS_DIR)):
        profile_path = os.path.join(TEST_PATIENTS_DIR, folder, "clinical_profile.json")
        if os.path.isfile(profile_path):
            with open(profile_path, "r", encoding="utf-8") as f:
                patients.append(json.load(f))
    return {"patients": patients}


@app.get("/api/cases")
def list_saved_cases():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT case_id, patient_name, status, created_at, updated_at FROM clinical_cases ORDER BY updated_at DESC"
        ).fetchall()
    return {"cases": [dict(r) for r in rows]}


@app.get("/api/cases/{case_id}")
def get_saved_case(case_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM clinical_cases WHERE case_id = ?", (case_id.strip(),)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    data = dict(row)
    data["state"] = json.loads(data.pop("state_json"))
    return data


@app.post("/api/cases/save")
def save_clinical_case(payload: CaseSaveRequest):
    cid = payload.case_id.strip()
    if not cid:
        raise HTTPException(status_code=400, detail="Case ID cannot be empty.")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    state_str = json.dumps(payload.state)

    with sqlite3.connect(DB_PATH) as conn:
        existing = conn.execute(
            "SELECT created_at FROM clinical_cases WHERE case_id = ?", (cid,)
        ).fetchone()
        created_at = existing[0] if existing else now
        conn.execute(
            """
            INSERT INTO clinical_cases (case_id, patient_name, status, created_at, updated_at, state_json)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id) DO UPDATE SET
                patient_name = excluded.patient_name,
                status = excluded.status,
                updated_at = excluded.updated_at,
                state_json = excluded.state_json
            """,
            (cid, payload.patient_name.strip(), payload.status, created_at, now, state_str),
        )
    return {"message": f"Case {cid} saved.", "case_id": cid, "updated_at": now}


@app.delete("/api/cases/{case_id}")
def delete_clinical_case(case_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM clinical_cases WHERE case_id = ?", (case_id.strip(),))
    return {"message": f"Case {case_id} deleted."}


@app.post("/api/stage1/triage")
def run_stage1_triage(payload: Stage1Request):
    demographics = {
        "age": payload.age,
        "family_history": payload.family_history,
        "duration_weeks": payload.duration_weeks,
    }
    responses = {
        "lump": payload.lump,
        "nipple_changes": payload.nipple_changes,
        "skin_changes": payload.skin_changes,
        "pain": payload.pain,
        "size_change": payload.size_change,
    }
    return evaluate_symptoms(responses, demographics)


@app.post("/api/stage2/mammogram")
async def run_stage2_mammogram(
    file: Optional[UploadFile] = File(None),
    patient_id: Optional[str] = Form(None),
):
    image_bytes = None
    source_label = "Uploaded Mammogram"

    if file is not None and file.filename:
        image_bytes = await file.read()
        source_label = file.filename
    elif patient_id:
        profile_path = os.path.join(TEST_PATIENTS_DIR, patient_id, "clinical_profile.json")
        if not os.path.exists(profile_path):
            raise HTTPException(status_code=404, detail="Virtual patient profile not found.")
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)
        mammo_file = profile.get("mammogram_file")
        if not mammo_file:
            raise HTTPException(status_code=400, detail=f"{patient_id} does not have a mammogram scan.")
        img_path = os.path.join(TEST_PATIENTS_DIR, patient_id, mammo_file)
        with open(img_path, "rb") as f:
            image_bytes = f.read()
        source_label = mammo_file
    else:
        raise HTTPException(status_code=400, detail="Please upload a mammogram image or select a virtual patient.")

    res = predict_mammogram_bytes(image_bytes)
    prob = res["probability"]
    suspicious = prob >= CLINICAL_THRESHOLD

    return {
        "source": source_label,
        "probability": prob,
        "threshold": CLINICAL_THRESHOLD,
        "suspicious": suspicious,
        "recommend_biopsy": suspicious,
        "original_b64": res["original_b64"],
        "gradcam_b64": res["gradcam_b64"],
        "classification": "Suspicious Finding (Biopsy Recommended)" if suspicious else "Benign on Imaging (Biopsy Spared)",
    }


@app.post("/api/stage3/histopathology")
async def run_stage3_histopathology(
    file: Optional[UploadFile] = File(None),
    patient_id: Optional[str] = Form(None),
):
    image_bytes = None
    source_label = "Uploaded Biopsy Slide"

    if file is not None and file.filename:
        image_bytes = await file.read()
        source_label = file.filename
    elif patient_id:
        profile_path = os.path.join(TEST_PATIENTS_DIR, patient_id, "clinical_profile.json")
        if not os.path.exists(profile_path):
            raise HTTPException(status_code=404, detail="Virtual patient profile not found.")
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)
        histo_file = profile.get("histopathology_file")
        if not histo_file:
            raise HTTPException(status_code=400, detail=f"{patient_id} does not have a histopathology slide.")
        img_path = os.path.join(TEST_PATIENTS_DIR, patient_id, histo_file)
        with open(img_path, "rb") as f:
            image_bytes = f.read()
        source_label = histo_file
    else:
        raise HTTPException(status_code=400, detail="Please upload a histopathology slide or select a virtual patient.")

    res = predict_histopathology_tta_bytes(image_bytes, passes=5)
    mean_prob = res["probability"]
    malignant = mean_prob >= CLINICAL_THRESHOLD

    return {
        "source": source_label,
        "probability": mean_prob,
        "tta_passes": res["tta_passes"],
        "threshold": CLINICAL_THRESHOLD,
        "malignant": malignant,
        "original_b64": res["original_b64"],
        "gradcam_b64": res["gradcam_b64"],
        "classification": "Confirmed Malignant (Urgent Oncology Referral)" if malignant else "Confirmed Benign (Malignancy Ruled Out)",
    }