import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from loader import load_documents
from cleaner import clean_documents
from chunker import chunk_documents
# from openai_client import ask_openai
from gemini_client import ask_gemini

# ------------------------
# 🔹 Helper: retrieve top chunks
# ------------------------
def build_context(index, metadata, query_embedding, chunked, top_k=3):
    distances, indices = index.search(query_embedding, top_k)
    context = "\n\n".join([chunked[int(idx)]['text'] for idx in indices[0]])
    return context

# ------------------------
# 🔹 Load RAG components
# ------------------------
@st.cache_resource
def load_rag_components():
    index = faiss.read_index("../embeddings/resume_index.faiss")
    metadata = np.load("../embeddings/resume_index_meta.npy", allow_pickle=True)
    docs = load_documents("../data")
    cleaned = clean_documents(docs)
    chunked = chunk_documents(cleaned)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return index, metadata, chunked, model

# ------------------------
# 🌐 Streamlit Page Setup
# ------------------------
st.set_page_config(page_title="PBot", page_icon="💬", layout="centered")

st.markdown("""
    <style>
        .title { text-align:center; font-size:2rem; font-weight:700; color:#1e293b; margin-top:-1rem; }
        .subtitle { text-align:center; font-size:1.1rem; color:#475569; margin-bottom:2rem; }
        .chat-bubble-user { background:#e2e8f0; color:#1e293b; border-radius:12px; padding:10px 14px; margin-bottom:6px; width:fit-content; max-width:80%; margin-left:auto; }
        .chat-bubble-bot { background:#1e293b; color:#fff; border-radius:12px; padding:10px 14px; margin-bottom:6px; width:fit-content; max-width:80%; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">👋 Welcome to PBot</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Ask anything about the résumé below!</div>', unsafe_allow_html=True)

# ------------------------
# ⚙️ Load components
# ------------------------
index, metadata, chunked, model = load_rag_components()

# ------------------------
# 💬 Chat Interface
# ------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_query = st.chat_input("Type your question here...")

if user_query:
    # Add user message
    st.session_state.chat_history.append(("user", user_query))

    with st.spinner("Thinking..."):
        # Embed and search
        query_embedding = model.encode([user_query], normalize_embeddings=True)
        context = build_context(index, metadata, query_embedding, chunked)

        # Ask Gemini using your Gemini client
        answer = ask_gemini(context, user_query)

    # Add bot response
    st.session_state.chat_history.append(("bot", answer))

# ------------------------
# 🧾 Display Conversation
# ------------------------
for sender, msg in st.session_state.chat_history:
    if sender == "user":
        st.markdown(f'<div class="chat-bubble-user">{msg}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble-bot">{msg}</div>', unsafe_allow_html=True)
