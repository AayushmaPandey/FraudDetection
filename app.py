import nest_asyncio
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import threading

nest_asyncio.apply()

app = FastAPI(
    title="eSewa Auth Anomaly Detection API",
    description="Detects suspicious login behavior for eSewa Hackathon 2026",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class LoginRequest(BaseModel):
    login_hour: float
    time_since_last_login_mins: float
    location_changed: int
    new_device: int
    login_attempts: int
    vpn_detected: int
    geo_ip_mismatch: int
    device_os_changed: int
    browser_changed: int
    rapid_reset_attempt: int
    photo_verify_failed: int
    session_duration_secs: float
    ip_risk_score: float
    same_device_logged_out: int

@app.get("/")
def home():
    return {
        "message": "eSewa Auth Anomaly Detection API 🚀",
        "team": "Your Team Name",
        "challenge": "Challenge 8 - Authentication Anomaly Detection"
    }

@app.get("/health")
def health():
    return {"status": "running ✅"}

@app.post("/predict")
def predict(data: LoginRequest):
    features = [[
        data.login_hour,
        data.time_since_last_login_mins,
        data.location_changed,
        data.new_device,
        data.login_attempts,
        data.vpn_detected,
        data.geo_ip_mismatch,
        data.device_os_changed,
        data.browser_changed,
        data.rapid_reset_attempt,
        data.photo_verify_failed,
        data.session_duration_secs,
        data.ip_risk_score,
        data.same_device_logged_out
    ]]
    
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    risk_score = round(probability[1] * 100, 1)
    
    if risk_score >= 70:
        status = "HIGH RISK 🚨"
        action = "BLOCK_LOGIN"
        alert = "SMS + Email alert sent!"
    elif risk_score >= 40:
        status = "MEDIUM RISK ⚠️"
        action = "REQUIRE_OTP"
        alert = "OTP verification required"
    else:
        status = "LOW RISK ✅"
        action = "ALLOW_LOGIN"
        alert = "None"
    
    return {
        "is_suspicious": bool(prediction),
        "risk_score": risk_score,
        "status": status,
        "action": action,
        "alert": alert,
        "details": {
            "new_device_detected": bool(data.new_device),
            "location_anomaly": bool(data.geo_ip_mismatch),
            "vpn_detected": bool(data.vpn_detected),
            "rapid_attempts": data.login_attempts > 3
        }
    }

def run():
    uvicorn.run(app, host="0.0.0.0", port=8000)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10000)

print("✅ FastAPI LIVE at http://localhost:8000")
print("📖 Docs at http://localhost:8000/docs")