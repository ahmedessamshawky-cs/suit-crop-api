from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

FEATURES = ["tds_ppm", "temp_c", "turbidity_ntu"]
crop_model = joblib.load("crop_model.joblib")
filt_model = joblib.load("filtration_model.joblib")

app = FastAPI()


class Reading(BaseModel):
    tds_ppm: float
    temp_c: float
    turbidity_ntu: float


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict")
def predict(r: Reading):
    # قاعدة أمان ثابتة: متحكمش على القراءات المتطرفة
    if r.temp_c < 0 or r.temp_c > 60 or r.tds_ppm > 4500 or r.turbidity_ntu > 500:
        return {"status": "outlier", "crop": "not_applicable", "needs_filtration": 0}
    x = pd.DataFrame([[r.tds_ppm, r.temp_c, r.turbidity_ntu]], columns=FEATURES)
    return {
        "status": "valid",
        "crop": str(crop_model.predict(x)[0]),
        "needs_filtration": int(filt_model.predict(x)[0]),
    }
