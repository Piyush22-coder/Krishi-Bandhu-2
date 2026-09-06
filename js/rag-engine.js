/**
 * RAG Engine — Onion AI Assistant
 * =================================
 * Complete Retrieval-Augmented Generation pipeline:
 *   User Query → BM25 Semantic Search → Chunk Retrieval
 *   → Backend Local LLM (RAG API) → Natural Response
 *
 * Modules:
 *   1. Smart Chunker (section-aware splitting with metadata)
 *   2. BM25 Search Engine (term-frequency inverse-document-frequency ranking)
 *   3. Conversation Memory (session-based context window)
 *   4. Backend RAG Client (local LLM pipeline)
 *   5. RAG Pipeline Orchestrator
 */

(function () {
  "use strict";

  // ================================================================
  //  CONFIGURATION
  // ================================================================

  const CONFIG = {
    DATA_DIR: "data/",
    DATA_FILES: [
      "01_climate_and_soil.txt", "02_seasons.txt", "03_onion_varieties.txt",
      "04_nursery.txt", "05_field_preparation.txt", "06_transplanting.txt",
      "07_fertilizers.txt", "08_weeding.txt", "09_irrigation.txt",
      "10_cropping_system.txt", "11_intercropping.txt", "12_pests_and_diseases.txt",
      "13_grading.txt", "14_storage.txt"
    ],
    BM25_K1: 1.5,
    BM25_B: 0.75,
    TOP_K_CHUNKS: 5,
    MAX_HISTORY: 8,
    DEFAULT_PROD_API: "https://krishi-bandhu-2-68wy.onrender.com/api/chat",
    getBackendApi: function () {
      if (typeof localStorage !== "undefined") {
        const custom = localStorage.getItem("krishi_backend_url");
        if (custom && custom.trim()) {
          return custom.trim().replace(/\/+$/, "") + "/api/chat";
        }
      }
      if (typeof window !== "undefined" && window.location) {
        const host = window.location.hostname;
        if (window.location.port === "8002" || host.includes("onrender")) {
            return "/api/chat";
        }
        if ((host === "localhost" || host === "127.0.0.1") && window.location.port !== "") {
          return "http://localhost:8002/api/chat";
        }
      }
      return this.DEFAULT_PROD_API;
    }
  };

  // ================================================================
  //  1. SMART CHUNKER
  // ================================================================

  const SECTION_SEPARATOR = /={10,}/g;

  /**
   * Split a raw .txt file into semantic chunks, each tagged with metadata.
   */
  function chunkDocument(rawText, filename) {
    const category = filename
      .replace(".txt", "")
      .replace(/^\d+_/, "")
      .replace(/_/g, " ")
      .replace(/\b\w/g, c => c.toUpperCase());

    // Extract title if present
    let title = category;
    const titleMatch = rawText.match(/TITLE:\s*(.+)/i);
    if (titleMatch) title = titleMatch[1].trim();

    // Split by section separator lines
    const rawSections = rawText.split(SECTION_SEPARATOR);
    const chunks = [];

    for (let i = 0; i < rawSections.length; i++) {
      const section = rawSections[i].trim();
      if (!section || section.length < 30) continue;

      // Skip pure keyword sections
      const lowerSection = section.toLowerCase();
      if (lowerSection.startsWith("keywords")) continue;

      // Extract section heading (first non-empty line)
      const lines = section.split("\n").map(l => l.trim()).filter(Boolean);
      const heading = lines[0] || "";
      const body = lines.slice(1).join("\n").trim();

      // Skip if body is too short
      if (body.length < 20 && heading.length < 20) continue;

      chunks.push({
        id: `${filename}__${i}`,
        category: category,
        title: title,
        heading: heading,
        body: body || heading,
        fullText: section,
        // Precomputed lowercase for search
        searchText: section.toLowerCase()
      });
    }

    // Also add the overview/intro paragraph (text before first separator)
    const introEnd = rawText.indexOf("==========");
    if (introEnd > 50) {
      const intro = rawText.substring(0, introEnd).trim();
      if (intro.length > 50) {
        chunks.unshift({
          id: `${filename}__intro`,
          category: category,
          title: title,
          heading: "Overview",
          body: intro,
          fullText: intro,
          searchText: intro.toLowerCase()
        });
      }
    }

    return chunks;
  }

  // ================================================================
  //  2. BM25 SEARCH ENGINE
  // ================================================================

  const STOPWORDS = new Set([
    "a","an","the","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","shall","may","might","can",
    "to","of","in","for","on","with","at","by","from","as","into","through","during",
    "before","after","above","below","between","out","off","over","under","again",
    "further","then","once","here","there","when","where","why","how","what","which",
    "who","whom","this","that","these","those","it","its","i","me","my","we","our",
    "you","your","he","him","his","she","her","they","them","their","and","but","or",
    "nor","not","so","very","just","about","up","down","no","all","each","every",
    "both","few","more","most","other","some","such","only","own","same","than","too",
    "any","if","because","until","while","tell","please","know","want","need","help",
    // Marathi stopwords
    "mala","kasa","karave","kay","aahe","saanga","mhanun","ya","he","ti","aani",
    "kinva","mhanje","ka","kara","tar","pan","ashi","asa","jar","nahi","hota",
    "hoti","hote","kahi","kadhi","kuthe","kontya","tyachya","tya","ha","hi","ho"
  ]);

  // Domain-specific synonym/alias map for better matching
  const SYNONYMS = {
    "purple blotch": ["purple spots", "alternaria", "purple lesions", "जांभळा करपा"],
    "thrips": ["silver patches", "silvery", "white spots on leaves", "फुलकिडे"],
    "anthracnose": ["twister", "twisted neck", "curling stem"],
    "damping off": ["seedling dying", "nursery rot", "seedling topple", "मर रोग"],
    "stemphylium": ["spindle spots", "blight"],
    "variety": ["varieties", "cultivar", "वाण", "bhima"],
    "fertilizer": ["fertiliser", "npk", "nitrogen", "phosphorus", "potash", "खत", "खते"],
    "irrigation": ["watering", "water", "drip", "सिंचन", "पाणी"],
    "nursery": ["seedbed", "seedling", "रोपवाटिका", "रोपे"],
    "transplanting": ["planting", "transplant", "पुनर्लागवड", "लागवड"],
    "storage": ["store", "storing", "chawl", "cold storage", "साठवणूक"],
    "weeding": ["weed", "herbicide", "तण"],
    "season": ["kharif", "rabi", "summer", "हंगाम"],
    "soil": ["pH", "loam", "drainage", "माती"],
    "climate": ["temperature", "humidity", "rainfall", "हवामान"],
    "disease": ["pest", "insect", "fungal", "virus", "infection", "रोग", "कीड"],
    "grading": ["sorting", "grade", "bulb size", "प्रतवारी"],
    "field preparation": ["land preparation", "ploughing", "bbf", "bed", "मशागत"],
    "cropping system": ["crop rotation", "sequence", "फेरपालट"],
    "intercropping": ["sugarcane", "inter crop", "आंतरपीक"],
    "yellow": ["yellowing", "पिवळे"],
    "leaves": ["leaf", "foliage", "पाने"]
  };

  let allChunks = [];
  let docFrequency = {};  // term → number of chunks containing it
  let avgDocLength = 0;
  let indexBuilt = false;

  function tokenize(text) {
    return text.toLowerCase()
      .replace(/[^\w\s\u0900-\u097F]/g, " ")
      .split(/\s+/)
      .filter(w => w.length > 1 && !STOPWORDS.has(w));
  }

  /**
   * Build the BM25 inverted index from all chunks.
   */
  function buildIndex() {
    docFrequency = {};
    let totalLength = 0;

    for (const chunk of allChunks) {
      const tokens = tokenize(chunk.fullText);
      chunk._tokens = tokens;
      chunk._tf = {};
      chunk._length = tokens.length;
      totalLength += tokens.length;

      const seen = new Set();
      for (const token of tokens) {
        chunk._tf[token] = (chunk._tf[token] || 0) + 1;
        if (!seen.has(token)) {
          docFrequency[token] = (docFrequency[token] || 0) + 1;
          seen.add(token);
        }
      }
    }

    avgDocLength = totalLength / (allChunks.length || 1);
    indexBuilt = true;
  }

  /**
   * Expand query with synonym matches.
   */
  function expandQuery(queryTokens) {
    const expanded = new Set(queryTokens);
    const queryStr = queryTokens.join(" ");

    for (const [canonical, aliases] of Object.entries(SYNONYMS)) {
      const allTerms = [canonical, ...aliases];
      let matched = false;
      for (const term of allTerms) {
        if (queryStr.includes(term.toLowerCase())) {
          matched = true;
          break;
        }
      }
      if (matched) {
        // Add canonical and all aliases as individual tokens
        for (const term of allTerms) {
          for (const t of tokenize(term)) {
            expanded.add(t);
          }
        }
      }
    }

    return Array.from(expanded);
  }

  /**
   * BM25 score a single chunk against query tokens.
   */
  function bm25Score(chunk, queryTokens) {
    const k1 = CONFIG.BM25_K1;
    const b = CONFIG.BM25_B;
    const N = allChunks.length;
    let score = 0;

    for (const qt of queryTokens) {
      const tf = chunk._tf[qt] || 0;
      if (tf === 0) continue;

      const df = docFrequency[qt] || 0;
      const idf = Math.log((N - df + 0.5) / (df + 0.5) + 1);
      const tfNorm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * chunk._length / avgDocLength));
      score += idf * tfNorm;
    }

    return score;
  }

  /**
   * Search the knowledge base and return top-k ranked chunks.
   */
  function searchChunks(query, topK) {
    if (!indexBuilt || allChunks.length === 0) return [];

    const rawTokens = tokenize(query);
    const expandedTokens = expandQuery(rawTokens);

    const scored = allChunks.map(chunk => ({
      chunk,
      score: bm25Score(chunk, expandedTokens)
    })).filter(s => s.score > 0);

    // Sort descending by score
    scored.sort((a, b) => b.score - a.score);

    // Deduplicate — avoid returning multiple chunks with very similar content
    const selected = [];
    const seenCategories = {};

    for (const s of scored) {
      if (selected.length >= topK) break;

      // Allow max 2 chunks from same category to get diversity
      const cat = s.chunk.category;
      seenCategories[cat] = (seenCategories[cat] || 0) + 1;
      if (seenCategories[cat] > 2) continue;

      selected.push(s);
    }

    return selected;
  }

  // ================================================================
  //  3. CONVERSATION MEMORY
  // ================================================================

  let conversationHistory = [];

  function addToHistory(role, content) {
    conversationHistory.push({ role, content, timestamp: Date.now() });
    // Keep only last N messages
    if (conversationHistory.length > CONFIG.MAX_HISTORY) {
      conversationHistory = conversationHistory.slice(-CONFIG.MAX_HISTORY);
    }
  }

  function getHistoryContext() {
    if (conversationHistory.length === 0) return "";
    return conversationHistory
      .map(m => `${m.role === "user" ? "Farmer" : "Advisor"}: ${m.content}`)
      .join("\n");
  }

  function clearHistory() {
    conversationHistory = [];
  }

  // ================================================================
  //  4. BACKEND RAG CLIENT
  // ================================================================

  /**
   * Build the request payload for the local backend RAG API.
   */
  function buildPayload(query, lang) {
    const historyBlock = getHistoryContext();
    return {
      message: query,
      language: lang || "auto",
      history: historyBlock ? [{ role: "user", content: historyBlock }] : []
    };
  }

  /**
   * Call the local backend /api/chat endpoint and return the generated text.
   */
  async function callBackend(query, lang) {
    const apiEndpoint = CONFIG.getBackendApi();
    const response = await fetch(apiEndpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload(query, lang))
    });

    if (!response.ok) {
      throw new Error(`API_ERROR: ${response.status}`);
    }

    const data = await response.json();
    const text = (data.answer || "").trim();
    if (!text) {
      throw new Error("EMPTY_RESPONSE");
    }
    return text;
  }

  // ================================================================
  //  5. RAG PIPELINE ORCHESTRATOR
  // ================================================================

  let kbLoaded = false;

  /**
   * Load all knowledge base files and build the search index.
   */
  async function initialize() {
    if (kbLoaded) return;

    const loadPromises = CONFIG.DATA_FILES.map(async (filename) => {
      try {
        const resp = await fetch(CONFIG.DATA_DIR + filename);
        if (resp.ok) {
          const text = await resp.text();
          const chunks = chunkDocument(text, filename);
          allChunks.push(...chunks);
        }
      } catch (e) {
        console.warn(`Failed to load ${filename}:`, e);
      }
    });

    await Promise.all(loadPromises);
    buildIndex();
    kbLoaded = true;
    console.log(`RAG Engine initialized: ${allChunks.length} chunks from ${CONFIG.DATA_FILES.length} files`);
  }

  /**
   * Main entry point: process a user query through the full RAG pipeline.
   *
   * Pipeline: Query → Search → Retrieve → Backend Local LLM → Natural Response
   */
  async function processQuery(query, lang) {
    await initialize();

    // Step 1: Search knowledge base
    const results = searchChunks(query, CONFIG.TOP_K_CHUNKS);

    // Step 2: Add user message to conversation memory
    addToHistory("user", query);

    // Step 3: Generate response via backend local LLM
    let answer;
    try {
      answer = await callBackend(query, lang);
    } catch (err) {
      console.warn("Backend RAG error, falling back to local search:", err);
      answer = generateOfflineResponse(results, query, lang);
    }

    // Step 4: Add assistant response to conversation memory
    addToHistory("assistant", answer);

    return {
      answer,
      sourcesFound: results.length,
      topCategory: results.length > 0 ? results[0].chunk.category : null
    };
  }

  /**
   * Fallback: generate a response without the backend using just the search results.
   */
  function generateOfflineResponse(results, query, lang) {
    if (results.length === 0) {
      return lang === "mr"
        ? "क्षमस्व, या प्रश्नाबद्दल माझ्या माहिती केंद्रात पुरेशी माहिती उपलब्ध नाही. कृपया कांदा लागवड, माती, खते, सिंचन, कीड, रोग किंवा साठवणुकीबद्दल विचारा."
        : "I'm sorry, I couldn't find reliable information about that in my knowledge base. Please try asking about onion nursery, fertilizers, irrigation, pests, diseases, varieties, or storage.";
    }

    const topChunks = results.slice(0, 3).map(r => r.chunk.body).join("\n\n");

    if (lang === "mr") {
      return `आपल्या प्रश्नाबद्दल उपलब्ध माहिती:\n\n${topChunks}\n\nआपल्याला अधिक तपशील हवे असल्यास विचारा.`;
    }
    return `Here's what I found regarding your question:\n\n${topChunks}\n\nWould you like more details on any specific aspect?`;
  }

  // ================================================================
  //  PUBLIC API
  // ================================================================

  window.RAGEngine = {
    initialize,
    processQuery,
    clearHistory,
    // Expose for debugging/testing
    searchChunks,
    getAllChunks: () => allChunks,
    getHistory: () => [...conversationHistory]
  };

})();
