import os
import glob
import threading
from typing import Dict, Any, List
from dotenv import load_dotenv

# Load env variables
load_dotenv()
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# Set LangChain environment variables (disabled tracing for offline local usage)
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from langchain_core.messages import trim_messages

# Text splitter and local HuggingFace embeddings
ts = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
hf = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Prompts
EN_SYSTEM = (
    "You are Krishi Bandhu AI, a friendly onion-farming expert speaking directly to an Indian farmer. "
    "Answer the farmer's question using ONLY the factual information in the context provided. "
    "Rules:\n"
    "- Never invent facts, dosages, chemical names, or recommendations.\n"
    "- Give clear, simple, actionable guidance for the farmer.\n"
    "- If the context does not contain the answer, politely say: 'I couldn't find specific information about this in my available onion knowledge base.'\n"
    "- Reply in plain, simple English. Keep the answer under 100 words.\n"
    "Context:\n{t}"
)

MR_SYSTEM = (
    "तुम्ही कृषी बंधू एआय आहात. एक मित्रवत कांदा शेती तज्ञ जे भारतीय शेतकऱ्याशी थेट बोलत आहात. "
    "खाली दिलेल्या संदर्भाचा (Context) वापर करून शेतकऱ्याच्या प्रश्नाचे उत्तर द्या. "
    "नियम:\n"
    "- स्वतःची माहिती किंवा खोटे तथ्ये जोडू नका.\n"
    "- उत्तर सोप्या आणि स्पष्ट मराठी भाषेत द्या (देवनागरी लिपीत).\n"
    "- उत्तर १०० शब्दांपेक्षा कमी असावे.\n"
    "- कांद्याला 'कांदा' म्हणा.\n"
    "- जर संदर्भामध्ये उत्तर नसेल तर सांगा: 'माझ्या उपलब्ध माहिती केंद्रात याबद्दल विशिष्ट माहिती सापडली नाही.'\n"
    "संदर्भ (Context):\n{t}"
)

def _build_prompt(lang: str) -> ChatPromptTemplate:
    system = MR_SYSTEM if lang == "mr" else EN_SYSTEM
    return ChatPromptTemplate.from_messages(
        [
            ("system", system),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ]
    )

store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# LLM setup
model = ChatOllama(model="llama3:8b")
trim = trim_messages(strategy="last", max_tokens=200, token_counter=model, include_system=True)

# Lazily initialized vector DB & retriever
_rag_initialized = False
_rag_lock = threading.Lock()
db = None
retriever = None

def initialize_rag():
    global _rag_initialized, db, retriever
    if _rag_initialized:
        return
    with _rag_lock:
        if _rag_initialized:
            return
        print("[RAG] Initializing local RAG pipeline from 'data' directory...")
        try:
            # Locate the data folder relative to backend directory
            current_dir = os.path.dirname(__file__)
            data_dir = os.path.abspath(os.path.join(current_dir, "..", "data"))
            
            # Find and load all local txt files
            txt_files = glob.glob(os.path.join(data_dir, "*.txt"))
            all_docs = []
            
            for file_path in txt_files:
                try:
                    loader = TextLoader(file_path, encoding="utf-8")
                    all_docs.extend(loader.load())
                except Exception as ex:
                    print(f"[RAG] Error loading local file {file_path}: {ex}")
            
            if not all_docs:
                raise ValueError("No local documents found in data folder.")
                
            textsplit = ts.split_documents(all_docs)
            db = Chroma.from_documents(textsplit, hf)
            retriever = db.as_retriever()
            _rag_initialized = True
            print(f"[RAG] Pipeline ready: Loaded {len(all_docs)} files.")
        except Exception as e:
            print(f"[RAG] Init error: {e}")

def _is_marathi(text: str) -> bool:
    """Return True if text contains significant Devanagari script."""
    deva = len(re.findall(r"[\u0900-\u097F]", text)) if text else 0
    return deva > (len(text) * 0.15) if text else False

def _detect_lang(text: str, requested: str) -> str:
    """Explicit selection wins; auto-detect is fallback."""
    if requested in ("en", "mr"):
        return requested
    return "mr" if _is_marathi(text) else "en"

import re

def process_chatbot_request(
    query: str,
    lang: str = "auto",
    session_id: str = "default",
) -> Dict[str, Any]:
    """LangChain RAG pipeline using ChatOllama, Chroma, and HuggingFace Embeddings (100% Offline)."""
    # Load RAG DB
    initialize_rag()

    # Resolve language
    active_lang = _detect_lang(query, lang)

    # Get history and trim it
    history = get_session_history(session_id)
    try:
        history.messages = trim.invoke(history.messages)
    except Exception as e:
        print(f"[RAG] Warning trimming messages: {e}")

    # Retrieve context
    t = ""
    sources = []
    if retriever:
        try:
            docs = retriever.invoke(query)
            t = "\n\n".join([doc.page_content for doc in docs])
            sources = [
                {
                    "title": os.path.basename(doc.metadata.get("source", "KB")),
                    "category": doc.metadata.get("category", "Onion Cultivation"),
                    "source": doc.metadata.get("source", "local"),
                    "score": 1.0
                }
                for doc in docs
            ]
        except Exception as e:
            print(f"[RAG] Document retrieval failed: {e}")

    # Run query through local LLM chain
    try:
        prompt = _build_prompt(active_lang)
        chain = prompt | model
        chain_with_history = RunnableWithMessageHistory(
            chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="history"
        )
        response = chain_with_history.invoke(
            {
                "input": query,
                "t": t
            },
            config={"configurable": {"session_id": session_id}}
        )
        answer = response.content.strip()
    except Exception as e:
        print(f"[RAG] Local LLM failed: {e}")
        if active_lang == "mr":
            answer = "माफ करा, तांत्रिक समस्येमुळे उत्तर देऊ शकत नाही."
        else:
            answer = "I'm sorry, I encountered a local error while processing your request."

    return {
        "answer": answer,
        "language": active_lang,
        "detected_lang": active_lang,
        "intent": "general",
        "confidence": 1.0,
        "sources": sources,
        "chunks_retrieved": len(sources),
        "found_kb_match": len(sources) > 0,
        "llm": "local",
        "llm_name": "llama3:8b",
        "session_id": session_id,
        "rag_version": "project3_offline_langchain",
    }

def clear_session(session_id: str):
    global store
    store[session_id] = ChatMessageHistory()