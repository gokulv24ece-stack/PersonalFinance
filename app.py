import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np
from transformers import pipeline
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# STEP 1: PDF Text Extraction
# ----------------------------
def extract_text_from_pdfs(uploaded_files):
    text = ""
    for pdf in uploaded_files:
        doc = fitz.open(stream=pdf.read(), filetype="pdf")
        for page in doc:
            text += page.get_text("text") + "\n"
    return text

# ----------------------------
# STEP 2: Chunking
# ----------------------------
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# ----------------------------
# STEP 3: Embeddings (No FAISS)
# ----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_model()

def embed_chunks(chunks):
    return embedding_model.encode(chunks)

def search_chunks(query, chunks, chunk_embeddings, top_k=3):
    query_vec = embedding_model.encode([query])
    sims = cosine_similarity(query_vec, chunk_embeddings)[0]
    top_indices = sims.argsort()[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

# ----------------------------
# STEP 4: Question Answering
# ----------------------------
qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

def answer_question(query, context):
    result = qa_model(question=query, context=context)
    return result["answer"]

# ----------------------------
# STEP 5: Streamlit UI
# ----------------------------
st.title("📘 StudyMate – AI Academic Assistant")

uploaded_files = st.file_uploader("Upload your study PDFs", type="pdf", accept_multiple_files=True)

if uploaded_files:
    st.success("✅ PDFs uploaded successfully!")
    text = extract_text_from_pdfs(uploaded_files)
    chunks = chunk_text(text)
    chunk_embeddings = embed_chunks(chunks)
    st.info("PDFs processed and indexed. You can now ask questions.")

    query = st.text_input("Ask a question about your study materials:")
    if query:
        retrieved_chunks = search_chunks(query, chunks, chunk_embeddings)
        context = " ".join(retrieved_chunks)
        answer = answer_question(query, context)
        
        st.subheader("📌 Answer")
        st.write(answer)

        with st.expander("🔍 Retrieved Context"):
            st.write(context)
