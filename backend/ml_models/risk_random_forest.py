import numpy as np
from sklearn.ensemble import RandomForestClassifier
import json

# Features: [temperature_c, humidity_pct, rainfall_mm, season_code (0:Kharif, 1:Late Kharif, 2:Rabi), waterlogged (0/1)]
# Targets: 0: Low Risk, 1: Moderate Risk, 2: High Risk

X_train = np.array([
    # Low Risk samples (Rabi dry, moderate temp)
    [20, 60, 10, 2, 0],
    [22, 65, 5, 2, 0],
    [18, 55, 0, 2, 0],
    [25, 50, 15, 2, 0],
    
    # Moderate Risk samples (Warm temp, moderate humidity)
    [28, 75, 40, 1, 0],
    [26, 70, 50, 1, 0],
    [24, 80, 60, 0, 0],
    [30, 65, 30, 2, 0],
    
    # High Risk samples (High humidity >80%, heavy rainfall, waterlogged)
    [28, 90, 150, 0, 1],
    [29, 95, 200, 0, 1],
    [30, 85, 120, 0, 1],
    [27, 88, 110, 1, 1],
    [25, 92, 90, 0, 1]
])

y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2])

# Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)
rf_model.fit(X_train, y_train)

RISK_LABELS = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk"
}

RISK_ADVICE = {
    "Low Risk": {
        "en": "Favorable environmental conditions for onion growth. Continue standard irrigation and scheduled fertilizer applications.",
        "mr": "कांदा पिकासाठी अनुकूल हवामान परिस्थिती. नियमित सिंचन आणि खत व्यवस्थापन चालू ठेवा."
    },
    "Moderate Risk": {
        "en": "Moderate humidity or temperature detected. Monitor leaves for early signs of thrips or leaf spots. Keep yellow sticky traps ready.",
        "mr": "मध्यम आर्द्रता नोंदवली गेली आहे. पानांवर फुलकिडे किंवा डागांची तपासणी करा. पिवळे चिकट सापळे लावावेत."
    },
    "High Risk": {
        "en": "High risk of fungal outbreaks (Purple Blotch / Anthracnose) due to excessive moisture/waterlogging! Ensure broad-bed furrow (BBF) drainage and apply preventative Mancozeb @ 0.25% spray.",
        "mr": "अतिवृष्टी किंवा साचलेल्या पाण्यामुळे बुरशीजन्य करपा रोगाचा मोठा धोका! गादीवाफ्यातून पाण्याचा त्वरित निचरा करा आणि मकाँझेब (०.२५%) ची प्रतिबंधात्मक फवारणी करा."
    }
}

def predict_risk(temp_c, humidity_pct, rainfall_mm, season_code=0, waterlogged=0):
    """
    Predict disease risk level using Random Forest.
    """
    feature_vector = np.array([[temp_c, humidity_pct, rainfall_mm, season_code, waterlogged]])
    pred_idx = rf_model.predict(feature_vector)[0]
    probabilities = rf_model.predict_proba(feature_vector)[0]
    confidence = float(np.max(probabilities))
    
    risk_level = RISK_LABELS[pred_idx]
    advice = RISK_ADVICE[risk_level]

    return {
        "risk_level": risk_level,
        "probability": confidence,
        "advice": advice,
        "algorithm": "Random Forest Classifier (20 Estimators)"
    }

if __name__ == "__main__":
    result = predict_risk(temp_c=29, humidity_pct=92, rainfall_mm=130, season_code=0, waterlogged=1)
    print("Test Risk Prediction:", json.dumps(result, indent=2))
