from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# =====================
# MODEL TRAIN (startup ma)
# =====================
def train_model():
    np.random.seed(42)
    n = 10000
    data = []

    for i in range(n):
        is_fraud = 1 if np.random.rand() < 0.05 else 0

        if is_fraud:
            login_hour = np.random.choice([0,1,2,3,4,22,23])
            time_since_last_login = np.random.uniform(0, 2)
            location_changed = 1
            new_device = 1
            login_attempts = np.random.randint(3, 10)
            vpn_detected = np.random.choice([0,1], p=[0.3, 0.7])
            geo_ip_mismatch = 1
            device_os_changed = 1
            browser_changed = 1
            rapid_reset_attempt = 1
            photo_verify_failed = np.random.choice([0,1], p=[0.2, 0.8])
            session_duration = np.random.uniform(0, 60)
            ip_risk_score = np.random.uniform(0.6, 1.0)
            same_device_logged_out = 0
        else:
            login_hour = np.random.randint(8, 22)
            time_since_last_login = np.random.uniform(12, 720)
            location_changed = np.random.choice([0,1], p=[0.95, 0.05])
            new_device = np.random.choice([0,1], p=[0.97, 0.03])
            login_attempts = np.random.randint(1, 2)
            vpn_detected = np.random.choice([0,1], p=[0.95, 0.05])
            geo_ip_mismatch = np.random.choice([0,1], p=[0.97, 0.03])
            device_os_changed = np.random.choice([0,1], p=[0.98, 0.02])
            browser_changed = np.random.choice([0,1], p=[0.95, 0.05])
            rapid_reset_attempt = np.random.choice([0,1], p=[0.99, 0.01])
            photo_verify_failed = np.random.choice([0,1], p=[0.95, 0.05])
            session_duration = np.random.uniform(120, 3600)
            ip_risk_score = np.random.uniform(0.0, 0.3)
            same_device_logged_out = np.random.choice([0,1], p=[0.98, 0.02])

        data.append({
            'login_hour': login_hour,
            'time_since_last_login_mins': time_since_last_login,
            'location_changed': location_changed,
            'new_device': new_device,
            'login_attempts': login_attempts,
            'vpn_detected': vpn_detected,
            'geo_ip_mismatch': geo_ip_mismatch,
            'device_os_changed': device_os_changed,
            'browser_changed': browser_changed,
            'rapid_reset_attempt': rapid_reset_attempt,
            'photo_verify_failed': photo_verify_failed,
            'session_duration_secs': session_duration,
            'ip_risk_score': ip_risk_score,
            'same_device_logged_out': same_device_logged_out,
            'is_suspicious': is_fraud
        })

    df = pd.DataFrame(data)
    X = df.drop('is_suspicious', axis=1)
    y = df['is_suspicious']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_bal, y_train_bal)

    print("✅ Model trained successfully!")
    return model

# Train model on startup
model = train_model()

# =====================
# FASTAPI APP
# =====================
app = FastAPI(
    title="eSewa Auth Anomaly Detection API",
    description="Detects suspicious login behavior — eSewa Hackathon 2026 Challenge 8",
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
        "challenge": "Challenge 8 - Authentication Anomaly Detection",
        "docs": "/docs"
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
