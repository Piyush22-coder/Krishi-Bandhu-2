import numpy as np
from sklearn.tree import DecisionTreeClassifier
import json

# Define feature names (symptoms)
SYMPTOMS = [
    "curling_leaves",
    "yellow_motling",
    "purple_brown_spots",
    "spindle_spots_pink_border",
    "twisted_elongated_neck",
    "seedling_topple_water_soaked",
    "diamond_straw_lesions",
    "silvery_white_patches"
]

# Disease Labels
DISEASES = [
    "Thrips Infestation",
    "Eriophyid Mite",
    "Purple Blotch (Alternaria porri)",
    "Stemphylium Blight",
    "Anthracnose / Twister Disease",
    "Damping-Off Disease",
    "Iris Yellow Spot Virus (IYSV)"
]

# Training Dataset (encoded feature vectors)
# [curling_leaves, yellow_motling, purple_brown_spots, spindle_spots_pink_border, twisted_elongated_neck, seedling_topple_water_soaked, diamond_straw_lesions, silvery_white_patches]
X_train = np.array([
    [1, 0, 0, 0, 0, 0, 0, 1], # Thrips
    [1, 1, 0, 0, 0, 0, 0, 0], # Mite
    [0, 0, 1, 0, 0, 0, 0, 0], # Purple Blotch
    [0, 1, 0, 1, 0, 0, 0, 0], # Stemphylium Blight
    [1, 1, 0, 0, 1, 0, 0, 0], # Anthracnose/Twister
    [0, 0, 0, 0, 0, 1, 0, 0], # Damping-off
    [1, 0, 0, 0, 0, 0, 1, 0], # IYSV
])

y_train = np.array([0, 1, 2, 3, 4, 5, 6])

# Initialize and train Decision Tree
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)

# Treatments Database sourced from 12_pests_and_diseases.txt
TREATMENTS = {
    "Thrips Infestation": {
        "en": "Plant barrier crops (2 rows maize/wheat 30 days prior). Spray Profenofos @ 0.1%, Carbosulfan @ 0.2%, or Fipronil @ 0.1% if thrips exceed 30/plant.",
        "mr": "लागवडीच्या ३० दिवस आधी मका किंवा गव्हाची संरक्षक ओळ लावा. फुलकिड्यांचे प्रमाण जास्त असल्यास प्रोफेनोफॉस (०.१%) किंवा फिप्रोनिल (०.१%) फवारावे.",
        "follow_ups": ["Are leaves twisting and curling?", "Do you see silvery patches on the foliage?"]
    },
    "Eriophyid Mite": {
        "en": "Spray Dicofol @ 0.2% as soon as yellow mottling appears on leaf edges. Repeat after 15 days or spray Sulphur @ 0.05%.",
        "mr": "पानांच्या कडांवर पिवळे डाग दिसताच डिकोफॉल (०.२%) किंवा गंधक (०.०५%) फवारावे. १५ दिवसांनी गरज असल्यास दुसरी फवारणी करा.",
        "follow_ups": ["Are the leaf edges showing yellow mottling?", "Are the leaves failing to open completely?"]
    },
    "Purple Blotch (Alternaria porri)": {
        "en": "Spray Mancozeb @ 0.25%, Hexaconazole @ 0.1%, or Propiconazole @ 0.1% at 10-15 day intervals. Avoid excess nitrogen.",
        "mr": "जांभळा करपा दिसताच मकाँझेब (०.२५%), हेक्झाकोनॅझोल (०.१%) किंवा प्रोपिकोनॅझोल (०.१%) १०-१५ दिवसांच्या अंतराने फवारावे.",
        "follow_ups": ["Are purplish-brown spots surrounded by yellow margins?", "Did the spots start from the tips of older leaves?"]
    },
    "Stemphylium Blight": {
        "en": "Spray Mancozeb @ 0.25% or Propiconazole @ 0.1% at 10-15 day intervals from 30 days after transplanting.",
        "mr": "मकाँझेब (०.२५%) किंवा प्रोपिकोनॅझोल (०.१%) चा १०-१५ दिवसांच्या अंतराने फवारा घ्यावा.",
        "follow_ups": ["Are spindle-shaped spots present with pinkish borders?", "Is the leaf blighting spreading from tip to base?"]
    },
    "Anthracnose / Twister Disease": {
        "en": "Perform soil treatment with Benomyl @ 0.2%. Foliar spray Mancozeb @ 0.25%. Plant on raised beds (BBF) to prevent waterlogging.",
        "mr": "मातीवर बेनोमिल (०.२%) प्रक्रिया करा. मकाँझेब (०.२५%) फवारा. पाणी साठू नये म्हणून गादीवाफ्यावर (BBF) लागवड करा.",
        "follow_ups": ["Is the neck/stem abnormally elongated and twisted?", "Are leaves drooping down and turning pale yellow?"]
    },
    "Damping-Off Disease": {
        "en": "Drench nursery beds with Captan/Thiram @ 0.2% or Copper Oxychloride @ 0.3%. Seed treatment with Thiram @ 2g/kg is essential.",
        "mr": "वाफ्यांवर कॉपर ऑक्सिक्लोराईड (०.३%) किंवा थायरम (०.२%) चे द्रावण टाकावे. बियाणास थायरम (२ ग्रॅम/किलो) चोळावे.",
        "follow_ups": ["Are young nursery seedlings toppling over at ground level?", "Do stems look soft and water-soaked?"]
    },
    "Iris Yellow Spot Virus (IYSV)": {
        "en": "Use virus-free transplants. Practice 3-year crop rotation. Control thrips vectors using Fipronil @ 0.1%. Avoid plant stress.",
        "mr": "निरोगी रोपे वापरा. ३ वर्षे पीक फेरपालट करा. कीटक वाहक फुलकिड्यांचे नियंत्रण करण्यासाठी फिप्रोनिल (०.१%) फवारावे.",
        "follow_ups": ["Do you notice diamond-shaped straw-colored spots?", "Are flower stalks bending or breaking?"]
    }
}

def predict_disease(symptoms_dict):
    """
    Predict disease based on symptom boolean dictionary.
    """
    feature_vector = np.array([[symptoms_dict.get(sym, 0) for sym in SYMPTOMS]])
    pred_idx = dt_model.predict(feature_vector)[0]
    probabilities = dt_model.predict_proba(feature_vector)[0]
    confidence = float(np.max(probabilities))
    
    disease_name = DISEASES[pred_idx]
    treatment_info = TREATMENTS[disease_name]

    return {
        "disease": disease_name,
        "confidence": confidence,
        "treatment": treatment_info,
        "algorithm": "Decision Tree Classifier"
    }

if __name__ == "__main__":
    test_sample = {
        "curling_leaves": 1,
        "silvery_white_patches": 1
    }
    result = predict_disease(test_sample)
    print("Test Prediction Result:", json.dumps(result, indent=2))
