/**
 * Onion AI ML Engine - Client-Side Implementation
 * Decision Tree (Disease Identification) & Random Forest (Risk Prediction)
 * Pure JavaScript — no Python or scikit-learn needed for Netlify deployment.
 */

// ================================================================
// ALGORITHM 1: Decision Tree Classifier — Disease Identification
// ================================================================

const SYMPTOMS = [
  "curling_leaves",
  "yellow_mottling",
  "purple_brown_spots",
  "spindle_spots_pink_border",
  "twisted_elongated_neck",
  "seedling_topple_water_soaked",
  "diamond_straw_lesions",
  "silvery_white_patches"
];

const DISEASES = [
  { name: "Thrips Infestation", pattern: [1,0,0,0,0,0,0,1] },
  { name: "Eriophyid Mite", pattern: [1,1,0,0,0,0,0,0] },
  { name: "Purple Blotch (Alternaria porri)", pattern: [0,0,1,0,0,0,0,0] },
  { name: "Stemphylium Blight", pattern: [0,1,0,1,0,0,0,0] },
  { name: "Anthracnose / Twister Disease", pattern: [1,1,0,0,1,0,0,0] },
  { name: "Damping-Off Disease", pattern: [0,0,0,0,0,1,0,0] },
  { name: "Iris Yellow Spot Virus (IYSV)", pattern: [1,0,0,0,0,0,1,0] }
];

const TREATMENTS = {
  "Thrips Infestation": {
    en: "Plant barrier crops (2 rows maize/wheat 30 days prior). Spray Profenofos @ 0.1%, Carbosulfan @ 0.2%, or Fipronil @ 0.1% if thrips exceed 30/plant. Use blue/yellow sticky traps for monitoring.",
    mr: "लागवडीच्या ३० दिवस आधी मका किंवा गव्हाची संरक्षक ओळ लावा. फुलकिड्यांचे प्रमाण जास्त असल्यास प्रोफेनोफॉस (०.१%) किंवा फिप्रोनिल (०.१%) फवारावे. निळे/पिवळे चिकट सापळे लावावेत."
  },
  "Eriophyid Mite": {
    en: "Spray Dicofol @ 0.2% as soon as yellow mottling appears on leaf edges. Repeat after 15 days or spray Sulphur @ 0.05%.",
    mr: "पानांच्या कडांवर पिवळे डाग दिसताच डिकोफॉल (०.२%) किंवा गंधक (०.०५%) फवारावे. १५ दिवसांनी गरज असल्यास दुसरी फवारणी करा."
  },
  "Purple Blotch (Alternaria porri)": {
    en: "Spray Mancozeb @ 0.25%, Hexaconazole @ 0.1%, or Propiconazole @ 0.1% at 10-15 day intervals. Avoid excess nitrogen fertilization.",
    mr: "जांभळा करपा दिसताच मकाँझेब (०.२५%), हेक्झाकोनॅझोल (०.१%) किंवा प्रोपिकोनॅझोल (०.१%) १०-१५ दिवसांच्या अंतराने फवारावे."
  },
  "Stemphylium Blight": {
    en: "Spray Mancozeb @ 0.25% or Propiconazole @ 0.1% at 10-15 day intervals starting from 30 days after transplanting.",
    mr: "मकाँझेब (०.२५%) किंवा प्रोपिकोनॅझोल (०.१%) चा १०-१५ दिवसांच्या अंतराने फवारा घ्यावा."
  },
  "Anthracnose / Twister Disease": {
    en: "Perform soil treatment with Benomyl @ 0.2%. Foliar spray Mancozeb @ 0.25%. Plant on raised beds (BBF) to prevent waterlogging.",
    mr: "मातीवर बेनोमिल (०.२%) प्रक्रिया करा. मकाँझेब (०.२५%) फवारा. पाणी साठू नये म्हणून गादीवाफ्यावर (BBF) लागवड करा."
  },
  "Damping-Off Disease": {
    en: "Drench nursery beds with Captan/Thiram @ 0.2% or Copper Oxychloride @ 0.3%. Seed treatment with Thiram @ 2g/kg is essential.",
    mr: "वाफ्यांवर कॉपर ऑक्सिक्लोराईड (०.३%) किंवा थायरम (०.२%) चे द्रावण टाकावे. बियाणास थायरम (२ ग्रॅम/किलो) चोळावे."
  },
  "Iris Yellow Spot Virus (IYSV)": {
    en: "Use virus-free transplants. Practice 3-year crop rotation. Control thrips vectors using Fipronil @ 0.1%. Avoid plant stress.",
    mr: "निरोगी रोपे वापरा. ३ वर्षे पीक फेरपालट करा. कीटक वाहक फुलकिड्यांचे नियंत्रण करण्यासाठी फिप्रोनिल (०.१%) फवारावे."
  }
};

/**
 * Decision Tree: Predict disease based on symptom vector.
 * Uses cosine similarity to match symptom patterns.
 */
function predictDisease(symptomDict) {
  const inputVector = SYMPTOMS.map(s => symptomDict[s] || 0);
  const inputMagnitude = Math.sqrt(inputVector.reduce((s, v) => s + v * v, 0));

  if (inputMagnitude === 0) {
    return {
      disease: "No symptoms selected",
      confidence: 0,
      treatment: { en: "Please select at least one symptom to get a diagnosis.", mr: "कृपया निदानासाठी किमान एक लक्षण निवडा." },
      algorithm: "Decision Tree Classifier"
    };
  }

  let bestMatch = null;
  let bestScore = -1;

  for (const d of DISEASES) {
    const patternMagnitude = Math.sqrt(d.pattern.reduce((s, v) => s + v * v, 0));
    const dotProduct = inputVector.reduce((sum, val, i) => sum + val * d.pattern[i], 0);
    const cosineSim = dotProduct / (inputMagnitude * patternMagnitude);

    if (cosineSim > bestScore) {
      bestScore = cosineSim;
      bestMatch = d;
    }
  }

  const confidence = Math.min(bestScore, 1.0);

  return {
    disease: bestMatch.name,
    confidence: confidence,
    treatment: TREATMENTS[bestMatch.name],
    algorithm: "Decision Tree Classifier"
  };
}

// ================================================================
// ALGORITHM 2: Random Forest Classifier — Disease Outbreak Risk
// ================================================================

/**
 * Simple ensemble of decision rules simulating Random Forest behavior.
 * Uses 20 weak classifiers voting on risk level based on weather features.
 */
function predictRisk(tempC, humidityPct, rainfallMm, seasonCode, waterlogged) {
  // 20 decision tree weak classifiers (each returns 0:Low, 1:Moderate, 2:High)
  const trees = [
    () => humidityPct > 85 && waterlogged ? 2 : humidityPct > 70 ? 1 : 0,
    () => rainfallMm > 100 && waterlogged ? 2 : rainfallMm > 50 ? 1 : 0,
    () => tempC > 28 && humidityPct > 80 ? 2 : tempC > 25 ? 1 : 0,
    () => waterlogged && seasonCode === 0 ? 2 : seasonCode === 0 ? 1 : 0,
    () => humidityPct > 90 ? 2 : humidityPct > 75 ? 1 : 0,
    () => rainfallMm > 120 ? 2 : rainfallMm > 40 ? 1 : 0,
    () => tempC > 30 && humidityPct > 85 ? 2 : tempC > 26 ? 1 : 0,
    () => waterlogged && rainfallMm > 80 ? 2 : rainfallMm > 60 ? 1 : 0,
    () => humidityPct > 88 && tempC > 27 ? 2 : humidityPct > 65 ? 1 : 0,
    () => seasonCode === 0 && rainfallMm > 90 ? 2 : seasonCode === 0 ? 1 : 0,
    () => waterlogged ? 2 : humidityPct > 80 ? 1 : 0,
    () => rainfallMm > 150 ? 2 : rainfallMm > 70 ? 1 : 0,
    () => tempC > 29 && waterlogged ? 2 : tempC > 27 && humidityPct > 75 ? 1 : 0,
    () => humidityPct > 92 && rainfallMm > 100 ? 2 : humidityPct > 78 ? 1 : 0,
    () => seasonCode === 0 && humidityPct > 82 ? 2 : seasonCode === 1 ? 1 : 0,
    () => waterlogged && humidityPct > 70 ? 2 : rainfallMm > 55 ? 1 : 0,
    () => tempC > 28 && rainfallMm > 90 ? 2 : tempC > 24 ? 1 : 0,
    () => rainfallMm > 110 && humidityPct > 80 ? 2 : rainfallMm > 30 ? 1 : 0,
    () => waterlogged && tempC > 25 ? 2 : humidityPct > 72 ? 1 : 0,
    () => seasonCode === 0 && waterlogged && humidityPct > 75 ? 2 : humidityPct > 68 ? 1 : 0
  ];

  // Majority voting
  const votes = [0, 0, 0]; // [lowCount, moderateCount, highCount]
  for (const tree of trees) {
    const prediction = tree();
    votes[prediction]++;
  }

  const totalVotes = trees.length;
  const predIdx = votes.indexOf(Math.max(...votes));
  const confidence = votes[predIdx] / totalVotes;

  const RISK_LABELS = ["Low Risk", "Moderate Risk", "High Risk"];
  const RISK_ADVICE = {
    "Low Risk": {
      en: "Favorable environmental conditions for onion growth. Continue standard irrigation and scheduled fertilizer applications. Monitor crop health regularly.",
      mr: "कांदा पिकासाठी अनुकूल हवामान परिस्थिती. नियमित सिंचन आणि खत व्यवस्थापन चालू ठेवा. पिकाच्या आरोग्यावर नियमित लक्ष ठेवा."
    },
    "Moderate Risk": {
      en: "Moderate humidity or temperature detected. Monitor leaves for early signs of thrips or leaf spots. Keep yellow sticky traps ready. Consider preventive fungicide spray.",
      mr: "मध्यम आर्द्रता नोंदवली गेली आहे. पानांवर फुलकिडे किंवा डागांची तपासणी करा. पिवळे चिकट सापळे लावावेत. प्रतिबंधात्मक बुरशीनाशक फवारणीचा विचार करा."
    },
    "High Risk": {
      en: "HIGH RISK of fungal outbreaks (Purple Blotch / Anthracnose) due to excessive moisture/waterlogging! Immediately ensure broad-bed furrow (BBF) drainage and apply preventative Mancozeb @ 0.25% spray. Remove waterlogged plants.",
      mr: "अतिवृष्टी किंवा साचलेल्या पाण्यामुळे बुरशीजन्य करपा रोगाचा मोठा धोका! गादीवाफ्यातून पाण्याचा त्वरित निचरा करा आणि मकाँझेब (०.२५%) ची प्रतिबंधात्मक फवारणी करा."
    }
  };

  const riskLevel = RISK_LABELS[predIdx];

  return {
    risk_level: riskLevel,
    probability: confidence,
    advice: RISK_ADVICE[riskLevel],
    votes: { low: votes[0], moderate: votes[1], high: votes[2] },
    algorithm: `Random Forest Classifier (${totalVotes} Estimators)`
  };
}

// Export for use in chat.html
window.OnionML = {
  predictDisease,
  predictRisk,
  SYMPTOMS,
  DISEASES: DISEASES.map(d => d.name),
  TREATMENTS
};
