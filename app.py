"""Suit-crop detector: AI API + web dashboard (served at "/")."""
import asyncio
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
FEATURES = ["tds_ppm", "temp_c", "turbidity_ntu"]
crop_model = joblib.load(BASE / "crop_model.joblib")
filt_model = joblib.load(BASE / "filtration_model.joblib")

# ------------------------------------------------------------------ settings
OUT_TEMP_MIN, OUT_TEMP_MAX = 0.0, 60.0     # outside these limits a reading is rejected
OUT_TDS_MAX = 4500.0
OUT_TURB_MAX = 500.0
TDS_DIV = 640.0          # ppm per dS/m
ECE_RATIO = 1.5          # soil salinity = 1.5 x irrigation-water salinity
SUITABLE = 0.80          # score needed to call a crop "Suitable"
MARGINAL = 0.50          # between MARGINAL and SUITABLE = "Marginal"
DEVICE_ONLINE_S = 20     # device is online if it talked to us within this time
WAIT_PICKUP_S = 60       # a measure request must be picked up within this time
WAIT_RESULT_S = 90       # and finished within this time
AUTO_FRESH_S = 30        # results posted by the device on its own count as "live" for this long
HISTORY_MAX = 300
AUTO_HISTORY_EVERY_S = 60
FLOW_TRACE_MAX = 90
AUTO_CHOICES = (0, 5, 15, 30, 60)   # minutes between automatic measurements (0 = off)
MAX_POLL_WAIT_S = 10.0

CROPS = {
    "wheat":     dict(name="Wheat",     emoji="🌾", a=6.0, b=7.1,  o=(15, 23), ab=(5, 27),  tss=30),
    "maize":     dict(name="Maize",     emoji="🌽", a=1.7, b=12.0, o=(18, 33), ab=(10, 47), tss=30),
    "cotton":    dict(name="Cotton",    emoji="🧶", a=7.7, b=5.2,  o=(22, 36), ab=(15, 42), tss=50),
    "sunflower": dict(name="Sunflower", emoji="🌻", a=4.8, b=5.0,  o=(17, 34), ab=(5, 45),  tss=50),
    "berseem":   dict(name="Berseem (Egyptian clover)", emoji="🍀", a=1.5, b=5.7, o=(16, 27), ab=(3, 35), tss=50),
}

PROBLEMS = {
    "no_flow": "No water flow detected. Start the pump and measure again.",
    "outlier": "The readings were outside the safe range (extreme temperature, TDS or turbidity) and were rejected.",
    "temp_fail": "The temperature sensor was not found. Check its wiring.",
    "warming_up": "Not enough stable readings yet. Try again.",
    "bad_data": "The device sent incomplete data.",
    "device_timeout": "The device did not answer. Check that it is powered, connected to Wi-Fi, and running the on-demand firmware.",
    "measure_timeout": "The device started but did not finish measuring in time. Try again.",
}

# ------------------------------------------------------------------ state (kept in memory)
LOCK = threading.Lock()
STATE = {
    "next_id": 1,
    "request": None,            # {"id", "state": "waiting"|"measuring", "created", "started"}
    "device_seen": 0.0,
    "latest": None,
    "history": [],
    "last_auto_history": 0.0,
    "last_auto_time": 0.0,
    "flow": {"lpm": None, "ts": 0.0},
    "flow_trace": [],           # [(timestamp, L/min)] newest last
    "settings": {"auto_minutes": 15},
    "last_auto_request": 0.0,
}


def _now() -> float:
    return time.time()


def _iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else _now(), tz=timezone.utc).isoformat()


# ------------------------------------------------------------------ crop rules (FAO salt tolerance + EcoCrop temperature)
def salinity_info(tds: float, c: dict):
    ece = ECE_RATIO * tds / TDS_DIV
    loss = max(0.0, ece - c["a"]) * c["b"]
    return ece, min(1.0, max(0.0, 1.0 - loss / 100.0))


def temperature_info(t: float, c: dict):
    o1, o2 = c["o"]
    a1, a2 = c["ab"]
    if t <= a1 or t >= a2:
        return 0.0, "outside"
    if o1 <= t <= o2:
        return 1.0, "optimal"
    if t < o1:
        return (t - a1) / (o1 - a1), "acceptable"
    return (a2 - t) / (a2 - o2), "acceptable"


def explain_crop(crop_id: str, tds: float, temp: float) -> dict:
    c = CROPS[crop_id]
    ece, s_sal = salinity_info(tds, c)
    s_temp, zone = temperature_info(temp, c)
    score = s_sal * s_temp
    max_tds = c["a"] / ECE_RATIO * TDS_DIV
    if s_sal >= 0.999:
        sal_txt = f"Salinity {tds:,.0f} ppm is within its tolerance (full yield up to about {max_tds:,.0f} ppm)."
    else:
        sal_txt = (f"Salinity {tds:,.0f} ppm is above its limit of about {max_tds:,.0f} ppm; "
                   f"expected yield is about {s_sal * 100:.0f}%.")
    o1, o2 = c["o"]
    a1, a2 = c["ab"]
    if zone == "optimal":
        temp_txt = f"Water temperature {temp:.1f} °C is in the optimal range ({o1}-{o2} °C)."
    elif zone == "acceptable":
        temp_txt = f"Water temperature {temp:.1f} °C is tolerable but not optimal (optimal {o1}-{o2} °C)."
    else:
        temp_txt = f"Water temperature {temp:.1f} °C is outside what it can grow in ({a1}-{a2} °C)."
    if score >= SUITABLE:
        verdict = "suitable"
    elif score >= MARGINAL:
        verdict = "marginal"
    else:
        verdict = "not_suitable"
    limiting = None
    if score < 0.999:
        limiting = "salinity" if s_sal < s_temp else ("temperature" if s_temp < s_sal else "both")
    return {
        "id": crop_id, "name": c["name"], "emoji": c["emoji"],
        "score": round(score, 3), "verdict": verdict, "limiting": limiting,
        "salinity_text": sal_txt, "temperature_text": temp_txt,
        "expected_yield_pct": round(s_sal * 100),
    }


# ------------------------------------------------------------------ analysis
def is_outlier(tds, temp, ntu) -> bool:
    return (temp < OUT_TEMP_MIN or temp > OUT_TEMP_MAX or tds > OUT_TDS_MAX or ntu > OUT_TURB_MAX)


def problem_result(status: str, source: str, readings: Optional[dict] = None, trigger: str = "") -> dict:
    return {"ok": False, "status": status, "message": PROBLEMS.get(status, status),
            "source": source, "trigger": trigger, "time": _iso(), "readings": readings or {}}


def analyze(tds: float, temp: float, ntu: float, flow: Optional[float], flow_alarm: int, source: str,
            trigger: str = "") -> dict:
    readings = {"tds_ppm": round(tds, 1), "temp_c": round(temp, 2), "turbidity_ntu": round(ntu, 1),
                "flow_lpm": None if flow is None else round(flow, 2)}
    if is_outlier(tds, temp, ntu):
        return problem_result("outlier", source, readings, trigger)

    x = pd.DataFrame([[tds, temp, ntu]], columns=FEATURES)
    classes = [str(c) for c in crop_model.classes_]
    proba = list(crop_model.predict_proba(x)[0])
    for i, cl in enumerate(classes):            # readings are valid, so "outlier" is not an answer
        if cl == "not_applicable":
            proba[i] = 0.0
    total = sum(proba) or 1.0
    proba = [p / total for p in proba]
    best_i = max(range(len(proba)), key=lambda i: proba[i])
    label, confidence = classes[best_i], proba[best_i]
    needs_filtration = bool(filt_model.predict(x)[0])

    crops = sorted((explain_crop(cid, tds, temp) for cid in CROPS), key=lambda d: -d["score"])
    alerts = []
    if needs_filtration:
        alerts.append({"level": "warning", "text":
                       "Turbidity is high for drip irrigation: filter the water to avoid clogging the emitters."})
    if flow_alarm == 1:
        alerts.append({"level": "danger", "text": "Flow is lower than normal: possible clog, closed valve or pump problem."})
    elif flow_alarm == 2:
        alerts.append({"level": "danger", "text": "Flow is higher than normal: possible leak or burst pipe."})
    if label == "no_suitable_crop":
        alerts.append({"level": "info", "text": "None of the five crops is suitable for this water right now."})

    ai = {"label": label, "confidence": round(confidence, 3),
          "crop_id": label if label in CROPS else None,
          "crop_name": CROPS[label]["name"] if label in CROPS else "No suitable crop",
          "emoji": CROPS[label]["emoji"] if label in CROPS else "⛔"}
    return {"ok": True, "status": "valid", "source": source, "trigger": trigger, "time": _iso(),
            "readings": readings, "needs_filtration": needs_filtration, "ai": ai, "crops": crops, "alerts": alerts}


def _summary(res: dict) -> dict:
    r = res.get("readings", {})
    ai = res.get("ai") or {}
    return {"time": res["time"], "source": res["source"], "trigger": res.get("trigger", ""), "ok": res["ok"],
            "tds_ppm": r.get("tds_ppm"), "temp_c": r.get("temp_c"), "turbidity_ntu": r.get("turbidity_ntu"),
            "flow_lpm": r.get("flow_lpm"), "confidence": ai.get("confidence"),
            "result": ai["crop_name"] if res["ok"] else res["message"]}


def _store(res: dict, add_history: bool = True):
    STATE["latest"] = res
    if add_history:
        STATE["history"].insert(0, _summary(res))
        del STATE["history"][HISTORY_MAX:]


def _set_flow(lpm: Optional[float]):
    """Live flow value (the only reading that is always live)."""
    if lpm is None:
        return
    t = _now()
    STATE["flow"] = {"lpm": round(float(lpm), 2), "ts": t}
    trace = STATE["flow_trace"]
    if not trace or t - trace[-1][0] >= 1.0:
        trace.append((t, round(float(lpm), 2)))
        del trace[:-FLOW_TRACE_MAX]


def _new_request(source: str) -> dict:
    req = {"id": STATE["next_id"], "state": "waiting", "created": _now(), "started": None, "source": source}
    STATE["next_id"] += 1
    STATE["request"] = req
    return req


def _expire_request():
    req = STATE["request"]
    if not req:
        return
    t = _now()
    if req["state"] == "waiting" and t - req["created"] > WAIT_PICKUP_S:
        STATE["request"] = None
        _store(problem_result("device_timeout", "device", trigger=req["source"]))
    elif req["state"] == "measuring" and t - req["started"] > WAIT_RESULT_S:
        STATE["request"] = None
        _store(problem_result("measure_timeout", "device", trigger=req["source"]))


def _auto_tick():
    """Creates the automatic measure request when it is due (called every few seconds)."""
    with LOCK:
        _expire_request()
        minutes = STATE["settings"]["auto_minutes"]
        if minutes <= 0 or STATE["request"] is not None:
            return
        t = _now()
        seen = STATE["device_seen"]
        if not seen or t - seen > DEVICE_ONLINE_S:
            return
        if t - STATE["last_auto_request"] >= minutes * 60:
            STATE["last_auto_request"] = t
            _new_request("auto")


async def _auto_loop():
    while True:
        await asyncio.sleep(5)
        try:
            _auto_tick()
        except Exception:
            pass


# ------------------------------------------------------------------ app
@asynccontextmanager
async def lifespan(_app):
    task = asyncio.create_task(_auto_loop())
    yield
    task.cancel()


app = FastAPI(title="Suit-crop detector", lifespan=lifespan)


class Manual(BaseModel):
    tds_ppm: float
    temp_c: float
    turbidity_ntu: float
    flow_lpm: Optional[float] = None


class Reading(BaseModel):                 # used by the current firmware (POST /predict)
    tds_ppm: float
    temp_c: float
    turbidity_ntu: float
    flow_lpm: Optional[float] = None
    flow_alarm: int = 0


class DeviceResult(BaseModel):            # used by the on-demand firmware
    id: int = 0
    status: str = "valid"
    tds_ppm: Optional[float] = None
    temp_c: Optional[float] = None
    turbidity_ntu: Optional[float] = None
    flow_lpm: Optional[float] = None
    flow_alarm: int = 0
    device_ms: Optional[float] = None     # time the device needed to measure


class Settings(BaseModel):
    auto_minutes: int


@app.get("/", response_class=HTMLResponse)
def home():
    page = BASE / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>Suit-crop detector API is running</h1><p>index.html is missing.</p>")
    return HTMLResponse(page.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/analyze")
def api_analyze(m: Manual):
    res = analyze(m.tds_ppm, m.temp_c, m.turbidity_ntu, m.flow_lpm, 0, "manual", "manual")
    with LOCK:
        _store(res)
    return res


@app.post("/api/measure")
def api_measure():
    with LOCK:
        _expire_request()
        req = STATE["request"] or _new_request("button")
        return {"id": req["id"], "state": req["state"]}


@app.post("/api/settings")
def api_settings(s: Settings):
    minutes = s.auto_minutes if s.auto_minutes in AUTO_CHOICES else 15
    with LOCK:
        STATE["settings"]["auto_minutes"] = minutes
        if minutes > 0 and STATE["last_auto_request"] == 0.0:
            STATE["last_auto_request"] = _now()
    return {"auto_minutes": minutes}


@app.get("/api/status")
def api_status():
    with LOCK:
        _expire_request()
        t = _now()
        seen = STATE["device_seen"]
        req = STATE["request"]
        minutes = STATE["settings"]["auto_minutes"]
        next_auto = None
        if minutes > 0:
            next_auto = max(0, round(STATE["last_auto_request"] + minutes * 60 - t)) if STATE["last_auto_request"] else minutes * 60
        flow = STATE["flow"]
        return {
            "device_online": bool(seen) and t - seen <= DEVICE_ONLINE_S,
            "device_seen_ago_s": None if not seen else round(t - seen, 1),
            "auto_live": bool(STATE["last_auto_time"]) and t - STATE["last_auto_time"] <= AUTO_FRESH_S,
            "request": None if req is None else {"id": req["id"], "state": req["state"], "source": req["source"],
                                                 "age_s": round(t - req["created"], 1)},
            "flow": {"lpm": flow["lpm"], "age_s": None if not flow["ts"] else round(t - flow["ts"], 1)},
            "flow_trace": [[round(t - ts, 1), v] for ts, v in STATE["flow_trace"]],
            "settings": {"auto_minutes": minutes, "choices": list(AUTO_CHOICES), "next_auto_in_s": next_auto},
            "latest": STATE["latest"],
        }


@app.get("/api/history")
def api_history():
    with LOCK:
        return STATE["history"]


@app.get("/api/device/poll")
async def device_poll(flow: Optional[float] = None, wait: float = 0.0):
    """The ESP32 calls this every few seconds with its live flow value.
    With wait=N the server holds the call up to N seconds and answers at once when a measure request appears."""
    wait = max(0.0, min(wait, MAX_POLL_WAIT_S))
    deadline = time.monotonic() + wait
    first = True
    while True:
        with LOCK:
            STATE["device_seen"] = _now()
            if first:
                _set_flow(flow)
                first = False
            _expire_request()
            req = STATE["request"]
            if req and req["state"] == "waiting":
                req["state"] = "measuring"
                req["started"] = _now()
                return {"measure": 1, "id": req["id"]}
        if time.monotonic() >= deadline:
            return {"measure": 0}
        await asyncio.sleep(0.1)


@app.post("/api/device/result")
def device_result(d: DeviceResult):
    status = d.status.strip().lower()
    with LOCK:
        t = _now()
        STATE["device_seen"] = t
        req = STATE["request"]
        trigger = req["source"] if req else "device"
        timing = None
        if req:
            timing = {"server_total_ms": round((t - req["created"]) * 1000),
                      "pickup_ms": round(((req["started"] or t) - req["created"]) * 1000),
                      "device_ms": None if d.device_ms is None else round(d.device_ms)}
        if d.flow_lpm is not None:
            _set_flow(d.flow_lpm)
        if status == "valid":
            if d.tds_ppm is None or d.temp_c is None or d.turbidity_ntu is None:
                res = problem_result("bad_data", "device", trigger=trigger)
            else:
                res = analyze(d.tds_ppm, d.temp_c, d.turbidity_ntu, d.flow_lpm, d.flow_alarm, "device", trigger)
        else:
            readings = {}
            if d.flow_lpm is not None:
                readings["flow_lpm"] = round(d.flow_lpm, 2)
            res = problem_result(status, "device", readings, trigger)
        res["timing"] = timing
        STATE["request"] = None
        _store(res)
        return {"ok": True}


@app.post("/predict")
def predict(r: Reading):
    """Used by the current firmware, which posts a reading every ~10 s on its own."""
    if is_outlier(r.tds_ppm, r.temp_c, r.turbidity_ntu):
        return {"status": "outlier", "crop": "not_applicable", "needs_filtration": 0}
    res = analyze(r.tds_ppm, r.temp_c, r.turbidity_ntu, r.flow_lpm, r.flow_alarm, "device-auto", "stream")
    with LOCK:
        t = _now()
        STATE["device_seen"] = t
        STATE["last_auto_time"] = t
        _set_flow(r.flow_lpm)
        add = t - STATE["last_auto_history"] >= AUTO_HISTORY_EVERY_S
        if add:
            STATE["last_auto_history"] = t
        _store(res, add_history=add)
    return {"status": "valid", "crop": res["ai"]["label"], "needs_filtration": int(res["needs_filtration"])}
