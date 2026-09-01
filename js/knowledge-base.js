/**
 * Onion AI Knowledge Base Engine
 * Loads all 14 .txt knowledge files and provides client-side RAG search.
 * For Netlify static deployment (no Python backend needed).
 */

const KNOWLEDGE_BASE = {};
const DATA_FILES = [
  "01_climate_and_soil.txt",
  "02_seasons.txt",
  "03_onion_varieties.txt",
  "04_nursery.txt",
  "05_field_preparation.txt",
  "06_transplanting.txt",
  "07_fertilizers.txt",
  "08_weeding.txt",
  "09_irrigation.txt",
  "10_cropping_system.txt",
  "11_intercropping.txt",
  "12_pests_and_diseases.txt",
  "13_grading.txt",
  "14_storage.txt"
];

const STOPWORDS = new Set([
  "what","is","the","for","in","of","to","and","how","on","a","an","should",
  "i","can","tell","me","about","my","are","do","does","which","be","it",
  "this","that","with","from","or","at","by","but","not","have","has",
  "was","were","will","would","could","there","their","they","them",
  "you","your","we","our","us","its","than","so","if","then","these",
  "those","any","all","each","both","few","more","most","other","some",
  "such","no","nor","only","own","same","too","very","just","because",
  "as","until","while","during","before","after","above","below","between",
  "through","into","up","down","out","off","over","under","again","further",
  "once","here","where","when","why","how","what","which","who","whom",
  "mala","kasa","karave","kay","aahe","saanga","mhanun","ya","he","ti",
  "tyachya","aani","kinva","mhanje"
]);

let kbLoaded = false;

/**
 * Load all .txt files from data/ directory into memory.
 */
async function loadKnowledgeBase() {
  if (kbLoaded) return;

  const loadPromises = DATA_FILES.map(async (filename) => {
    try {
      const resp = await fetch(`data/${filename}`);
      if (resp.ok) {
        const text = await resp.text();
        const key = filename.replace(".txt", "");
        KNOWLEDGE_BASE[key] = text;
      }
    } catch (e) {
      console.warn(`Could not load ${filename}:`, e);
    }
  });

  await Promise.all(loadPromises);
  kbLoaded = true;
  console.log(`Knowledge base loaded: ${Object.keys(KNOWLEDGE_BASE).length} files`);
}

/**
 * Extract meaningful query terms from user input.
 */
function extractQueryTerms(query) {
  const words = query.toLowerCase().replace(/[^\w\s\u0900-\u097F]/g, "").split(/\s+/);
  return words.filter(w => w.length > 1 && !STOPWORDS.has(w));
}

/**
 * Search the knowledge base and return ranked matching paragraphs.
 */
function searchKnowledgeBase(query) {
  const queryTerms = extractQueryTerms(query);
  if (queryTerms.length === 0) return [];

  const scoredChunks = [];

  for (const [category, content] of Object.entries(KNOWLEDGE_BASE)) {
    // Split into paragraphs (separated by double newline or section markers)
    const paragraphs = content.split(/\n\n+/);

    for (const para of paragraphs) {
      const paraLower = para.toLowerCase();
      if (paraLower.trim().length < 20) continue; // skip tiny lines

      let score = 0;
      let exactPhraseBonus = 0;

      // Check if the full query appears as a substring (exact phrase match)
      if (paraLower.includes(query.toLowerCase().trim())) {
        exactPhraseBonus = 5;
      }

      for (const term of queryTerms) {
        if (paraLower.includes(term)) {
          score += 1;
          // Bonus for term appearing in section headers
          if (para.includes("==") || para.startsWith("CATEGORY") || para.startsWith("TITLE")) {
            score += 0.5;
          }
        }
      }

      // Normalize by number of query terms for relevance
      const normalizedScore = (score + exactPhraseBonus) / queryTerms.length;

      if (score > 0) {
        scoredChunks.push({
          category,
          text: para.trim(),
          score: normalizedScore,
          rawScore: score
        });
      }
    }
  }

  // Sort by score descending
  scoredChunks.sort((a, b) => b.score - a.score || b.rawScore - a.rawScore);

  // Return top 3 most relevant chunks, avoiding duplicates
  const seen = new Set();
  const results = [];
  for (const chunk of scoredChunks) {
    const key = chunk.text.substring(0, 80);
    if (!seen.has(key) && results.length < 3) {
      seen.add(key);
      results.push(chunk);
    }
  }

  return results;
}

/**
 * Format a conversational response from search results.
 */
function formatResponse(results, lang) {
  if (results.length === 0) {
    if (lang === "mr") {
      return "क्षमस्व, आमच्या कांदा शेती माहिती केंद्रात या विशिष्ट प्रश्नाबद्दल पुरेशी माहिती सध्या उपलब्ध नाही. कृपया कांदा लागवड, माती, हवामान, खते, सिंचन, कीड, रोग किंवा साठवणुकीबद्दल विचारा!";
    }
    return "I'm sorry, I couldn't find reliable information about that specific question in our onion farming knowledge base. Please try asking about climate, soil, nursery, fertilizers, irrigation, pests, diseases, or storage!";
  }

  const contextText = results.map(r => r.text).join("\n\n");

  if (lang === "mr") {
    return `नमस्कार! कांदा लागवडीबाबत आपल्या प्रश्नाचे उत्तर:\n\n${contextText}\n\nआपल्याला आणखी काही माहिती हवी असल्यास विचारा!`;
  }

  return `Hello! Here is the relevant guidance for your onion crop:\n\n${contextText}\n\nWould you like more details on any specific farming practice?`;
}

/**
 * Main chat function: search KB and return formatted answer.
 */
async function chatQuery(query, lang) {
  await loadKnowledgeBase();
  const results = searchKnowledgeBase(query);
  return {
    answer: formatResponse(results, lang),
    foundMatch: results.length > 0,
    topCategory: results.length > 0 ? results[0].category : null
  };
}

// Export for use in chat.html
window.OnionKB = {
  loadKnowledgeBase,
  searchKnowledgeBase,
  chatQuery,
  formatResponse
};
