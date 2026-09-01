# Krishi Bandhu — V2 Evaluation Report (Baseline)

Date: 2026-08-15
Environment: Intel i5-12450H, 15.7 GB RAM, CPU-only, warm server (models pre-loaded)

This report records the **baseline** measurements of the current local RAG pipeline
BEFORE any V2 optimization. Per the V2 prompt's most important rule, nothing was
modified until these numbers were collected.

## Summary Table

| Metric | Baseline |
|---|---|
| Total questions evaluated | 80 |
| English retrieval (top-3 category match) | 70.6% (36/51) |
| Marathi retrieval | 70.0% (7/10) |
| Roman-Marathi retrieval | 50.0% (3/6) |
| Mixed-language retrieval | 66.7% (2/3) |
| Overall in-domain retrieval | 68.6% (48/70) |
| Domain-guard true positives | 74 |
| Domain-guard true negatives | 5 |
| Domain-guard false positives | 0 |
| Domain-guard false negatives (leaks) | 1 |
| Domain rejection latency | 0.09 s |
| Avg chat latency | 9.9 s |
| Median chat latency | 9.1 s |
| p95 chat latency | 20.9 s |
| Max chat latency | 46.1 s |
| English avg latency | 7.6 s |
| Marathi avg latency | 17.3 s |

## Retrieval Accuracy

Retrieval is measured as: does at least one of the top-3 retrieved sources belong
to the expected knowledge-base category for the question.

- **English in-domain:** 70.6% — strongest.
- **Marathi in-domain:** 70.0% — comparable to English; BGE-M3 cross-lingual matching works.
- **Roman-Marathi:** 50.0% — weakest. Roman (Latin-script) Marathi queries match poorly
  against Devanagari/English chunks. This is a real retrieval weakness.
- **Mixed:** 66.7%.

Note: several "mismatches" are non-fatal — the correct category appears later than
top-3, or an adjacent category (e.g., weeding vs. pests) was retrieved. A stricter
top-1 measure would be lower.

## Domain Guard

- 5 of 6 out-of-domain questions correctly rejected (`intent=out_of_domain`).
- **1 false negative:** `"आज हवामान कसे आहे?"` (today's weather) leaked through as
  `general`. Because "हवामान" (climate) is an allowed keyword and it retrieved
  climate/soil chunks, the guard allowed it. The off-topic marker list lacks a
  Marathi weather trigger.
- Rejection is fast (0.09 s) because it never touches the LLM.

## Generation — Marathi Quality (the core problem)

Visual inspection of all 12 Marathi answers reveals **two critical failures**:

### 1. Output is Hindi, not Marathi
Despite routing through "Navarasa" (an Indic SFT model), the produced text is
predominantly **Hindi grammar** mixed with English terms:
- `[46]` "…उपयोग करके उचित वृद्धि और रखरखाव के लिए बढ़ने की आवश्यकता होती है"
- `[47]` "…बीज की आवश्यकता होती है एक हेक्टेयर के लिए"
- `[74]` "यदि आपका अंडे की फसल अच्छी नहीं होती है…"

These are Hindi constructions, not natural Marathi. The translation layer fails to
produce Marathi even though the user asked in Marathi.

### 2. Information hallucination / wrong content
- `[51]` "आलू के बीजों को लगाने की तारीख" — talks about **potato seed planting date**
  for a storage question. Completely wrong.
- `[52]` Variety question answered with unrelated irrigation (BBF/सिंचाई) text.
- `[46]` "onion varieties require 15 टन FYM…" — crop/semantics confused; "व्हिस्कोमॉस्ट"
  for vermicompost.
- `[68]` (leaked) answered in Hindi about car engine instead of rejecting.

### 3. Terminology accuracy
Accepted Marathi agricultural terms (खत, नत्र, स्फुरद, पालाश, करपा, सिंचन, माती,
रोपवाटिका, लागवड) are not reliably preserved. Technical/English terms are often
left as-is or transliterated inconsistently.

## Generation — English Quality

English answers are generally **grounded and correct** (Qwen2.5-1.5B on retrieved
context), e.g. soil pH 6.0-7.5, thrips control, storage 30-35°C. A few are verbose
and occasionally include soft suggestions not strictly in context, but no hard
hallucinations observed in the English set.

## Voice (not re-measured this pass)

Baseline from prior work:
- Marathi STT: ~12-16 s for 17 s audio; English STT: ~1.7-3 s.
- TTS: edge-tts, ~1-2 s per phrase, network-dependent.

## Performance Bottleneck

- Marathi avg 17.3 s vs English 7.6 s — the gap is the **cross-encoder reranker**
  (20-34 s CPU) plus the **two-model generation** (Qwen EN → Navarasa MR).
- p95 20.9 s and max 46.1 s are dominated by Marathi queries.

## Prompt-Variant Tests (Step 7-8 evidence)

Standalone tests on Navarasa (`Q4_K_M.gguf`) and Qwen2.5-1.5B (`qwen2.5-1.5b-instruct-q4_k_m.gguf`),
CPU-only, on the same grounded English source sentences:

**Navarasa prompt variants:**
- `current` ("Translate following sentence to Marathi. Keep numbers, units and
  technical terms unchanged."): onion->"अंडी उत्पादन" (egg production), FYM->
  "फार्म-यंत्रणे" (machinery), Hindi "सब्जी". Poor.
- `v2_strong` (explicit "natural Marathi grammar, not Hindi, preserve terminology"):
  spacing answer correct & natural ("15 सेंमी. अंतर आनी 10 सेंमी..."); but FYM->
  "फार्म-मायने" (machinery again) and occasional Konkani drift ("आसतली"). Mixed.
- `v3_shot` (one-shot example): FYM->"प्रति हेक्टर १५ टन शेणखत द्यावे." (perfect,
  correct शेणखत terminology!) but **overfits** — echoes the example for other inputs
  and refuses/echoes English for thrips. Not usable as-is.

**Qwen2.5-1.5B direct-Marathi test** (single-model idea): garbled pseudo-Marathi,
hallucinated numbers ("15 अंटारला", "2.3 cm"), "अंडे" for seedling. Much worse than
Navarasa. Confirms Qwen 1.5B is not viable for Marathi generation.

**Conclusion from tests:** the problem is a **model-capability** issue, not a prompt
issue. No prompt tweak on these two small CPU models reliably produces natural Marathi
with correct agricultural terminology. The best single output observed was the Navarasa
one-shot (शेणखत), but one-shot overfitting makes it unsafe to apply universally.

## Conclusions (evidence-based)

1. **Marathi quality failure is in the GENERATION layer** (Qwen→Navarasa translation
   producing Hindi), not primarily in retrieval, language detection, or STT.
   Retrieval for Marathi is actually decent (70%).
2. **The Navarasa model does not reliably produce Marathi** for this translate-style
   prompt — it emits Hindi-dominant text and hallucinates on some inputs.
3. **Roman-Marathi retrieval is weak** (50%) and worth a targeted fix.
4. **Domain guard has 1 Marathi weather leak** to fix.
5. **Reranker cost is the latency bottleneck** for Marathi and needs an A/B benefit check.

Raw per-question data: `evaluation/results.json`.
