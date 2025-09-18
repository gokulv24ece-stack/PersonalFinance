# finance_chatbot_app.py
# Streamlit Personal Finance Chatbot prototype
# Save this file in your VS Code workspace: personal_finance_chatbot/finance_chatbot_app.py

import streamlit as st
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline

# ----------------------
# Utility / model loading
# ----------------------
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_generation_model():
    # Flan-T5 small is instruction tuned and good for short responses/summaries
    return pipeline("text2text-generation", model="google/flan-t5-small", device=-1)

@st.cache_resource
def load_qa_model():
    # QA pipeline for short fact extraction when we have retrieved context
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad", device=-1)

embed_model = load_embed_model()
gen_model = load_generation_model()
qa_model = load_qa_model()

# ----------------------
# Text extraction & chunks
# ----------------------
def extract_text_from_pdfs(uploaded_files):
    text = ""
    for f in uploaded_files:
        try:
            doc = fitz.open(stream=f.read(), filetype="pdf")
            for page in doc:
                text += page.get_text("text") + "\n"
        except Exception as e:
            st.warning(f"Could not read {f.name}: {e}")
    return text

def chunk_text_by_chars(text, chunk_size=800, overlap=150):
    if not text:
        return []
    chunks = []
    i = 0
    while i < len(text):
        end = i + chunk_size
        chunk = text[i:end]
        chunks.append(chunk.strip())
        i = end - overlap
    return chunks

# ----------------------
# FAISS helper
# ----------------------
def build_faiss_index(chunks):
    if len(chunks) == 0:
        return None, None
    embs = embed_model.encode(chunks, convert_to_numpy=True)
    # normalize for cosine similarity
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embs = embs / norms
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)  # inner product on normalized vectors = cosine
    index.add(embs.astype("float32"))
    return index, embs

def retrieve_topk(query, index, chunks, k=3):
    if index is None or len(chunks) == 0:
        return []
    qvec = embed_model.encode([query], convert_to_numpy=True)
    qvec = qvec / (np.linalg.norm(qvec, axis=1, keepdims=True) + 1e-9)
    D, I = index.search(qvec.astype("float32"), k)
    results = []
    for idx in I[0]:
        if 0 <= idx < len(chunks):
            results.append(chunks[idx])
    return results

# ----------------------
# Budget analytics
# ----------------------
def compute_budget_summary(income, expenses):
    total_expenses = sum(expenses.values())
    savings = (income - total_expenses) if income is not None else 0
    savings_rate = (savings / income * 100) if income and income > 0 else 0
    expense_pct = {}
    for k, v in expenses.items():
        expense_pct[k] = (v / total_expenses * 100) if total_expenses > 0 else 0
    return {
        "income": income,
        "total_expenses": total_expenses,
        "savings": savings,
        "savings_rate": savings_rate,
        "expense_percentage": expense_pct
    }

def spending_insights_from_percentages(expense_pct):
    insights = []
    # flag categories > 30% of expenses
    for k, pct in expense_pct.items():
        if pct >= 40:
            insights.append(f"High spending alert: {k} is {pct:.1f}% of expenses — consider cutting or optimizing.")
        elif pct >= 25:
            insights.append(f"Consider reviewing {k} ({pct:.1f}% of expenses) for possible savings.")
    if not insights:
        insights.append("Spending looks reasonably balanced across categories.")
    return insights

# ----------------------
# Text generation wrappers
# ----------------------
def generate_budget_summary_text(summary, persona_label="Student"):
    # prompt for the text generation model
    persona_text = "Use simple language and examples for a student." if persona_label == "Student" else "Be concise and formal for a professional."
    prompt = (
        f"You are a helpful financial assistant. {persona_text}\n\n"
        f"Create a short budget summary from these facts:\n"
        f"Income: {summary['income']}\n"
        f"Total expenses: {summary['total_expenses']}\n"
        f"Savings: {summary['savings']}\n"
        f"Savings rate: {summary['savings_rate']:.1f}%\n"
        f"Top expense breakdown: {', '.join([f'{k}:{v:.1f}%' for k,v in summary['expense_percentage'].items()])}\n\n"
        "Give 3 actionable suggestions and a 1-sentence disclaimer (no legal/tax advice). Keep it under 150 words."
    )
    try:
        out = gen_model(prompt, max_length=220, do_sample=False)[0]["generated_text"]
        return out
    except Exception:
        # fallback manual summary
        lines = [
            f"Income: {summary['income']}, Expenses: {summary['total_expenses']}, Savings: {summary['savings']} ({summary['savings_rate']:.1f}%).",
            "Suggestions:",
        ]
        lines += [f"- Reduce high-cost categories." , "- Set a monthly automated transfer to savings.", "- Re-evaluate discretionary spending."]
        lines.append("Disclaimer: This is general information, not financial or tax advice.")
        return "\n".join(lines)

def generate_answer_from_context(question, context, persona_label):
    # Compose persona
    persona_text = "Explain simply and give examples." if persona_label == "Student" else "Be concise and include practical metrics."
    prompt = (
        f"You are a helpful financial assistant. {persona_text}\n\nContext: {context}\n\n"
        f"Question: {question}\nAnswer in a concise, actionable way. Include up to 3 action items and a short disclaimer."
    )
    try:
        out = gen_model(prompt, max_length=256, do_sample=False)[0]["generated_text"]
        return out
    except Exception:
        # fallback: try QA pipeline if available (extractive)
        try:
            qa_res = qa_model(question=question, context=context if context else "")
            return qa_res.get("answer", "I don't know. Please give more details or upload documents.")
        except Exception:
            return "Sorry, I couldn't generate an answer. Try a simpler question."

# ----------------------
# Streamlit UI
# ----------------------
st.set_page_config(page_title="Personal Finance Chatbot", layout="wide")
st.title("💬 Personal Finance Chatbot — StudyMate Finance Module")

# Sidebar: profile and doc upload
with st.sidebar:
    st.header("User profile")
    persona = st.radio("Select profile", ["Student", "Professional"])
    st.markdown("**Optional:** upload bank statements or budgets (PDF). These will be used to ground answers.")
    uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    st.markdown("---")
    st.markdown("**Run instructions**")
    st.markdown("1. Put income & expense values in Dashboard.  \n2. Click Generate/Ask.")

# Prepare docs (extract + build index)
if uploaded_files:
    with st.spinner("Processing uploaded documents..."):
        raw_text = extract_text_from_pdfs(uploaded_files)
        chunks = chunk_text_by_chars(raw_text)
        index, embs = build_faiss_index(chunks)
    st.success(f"Processed documents. {len(chunks)} chunks indexed.")
else:
    chunks = []
    index = None

# Tabs for the app sections
tabs = st.tabs(["Dashboard", "Spending Insights", "Chat", "Documents & Export"])

# ----------------------
# Dashboard: budget inputs and summary
# ----------------------
with tabs[0]:
    st.header("Budget Dashboard")
    col1, col2 = st.columns(2)
    with col1:
        income = st.number_input("Monthly Income (₹ or $)", min_value=0.0, value=20000.0, step=1000.0)
        st.markdown("Enter monthly income")
    with col2:
        st.markdown("Enter your typical monthly expenses by category")
        default_categories = ["Rent", "Food", "Transport", "Utilities", "Entertainment", "Other"]
        expenses = {}
        for cat in default_categories:
            expenses[cat] = st.number_input(f"{cat}", min_value=0.0, value=1000.0)
    if st.button("Generate Budget Summary"):
        summary = compute_budget_summary(income, expenses)
        summary_text = generate_budget_summary_text(summary, persona)
        st.subheader("Budget summary")
        st.write(summary_text)
        # show numeric facts
        st.metric("Monthly Income", f"{summary['income']:.2f}")
        st.metric("Total Expenses", f"{summary['total_expenses']:.2f}")
        st.metric("Estimated Savings", f"{summary['savings']:.2f} ({summary['savings_rate']:.1f}%)")
        # downloadable summary
        downloadable = f"Budget Summary\n\n{summary_text}\n\nNumeric facts:\nIncome: {summary['income']}\nTotal expenses: {summary['total_expenses']}\nSavings: {summary['savings']}\nSavings rate: {summary['savings_rate']:.1f}%"
        st.download_button("Download summary (txt)", downloadable, file_name="budget_summary.txt")

# ----------------------
# Spending Insights
# ----------------------
with tabs[1]:
    st.header("Spending Insights & Suggestions")
    # If user didn't generate summary above, compute from fields in sidebar
    # For clarity, recompute using placeholders if not set
    # Use cached last inputs: try to read from session state or compute now from displayed inputs
    try:
        # reusing variables from Dashboard scope
        summary = compute_budget_summary(income, expenses)
    except Exception:
        st.info("Enter your budget in Dashboard to see insights.")
        summary = None

    if summary:
        exp_pct = summary["expense_percentage"]
        st.subheader("Expense breakdown (%)")
        # show as a simple table
        for k, v in exp_pct.items():
            st.write(f"- {k}: {v:.1f}%")
        st.subheader("Actionable insights")
        insights = spending_insights_from_percentages(exp_pct)
        for it in insights:
            st.write(f"- {it}")

# ----------------------
# Chat tab: conversational interface
# ----------------------
with tabs[2]:
    st.header("Ask your finance questions (conversational)")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # list of (role, text)

    # display history
    for role, text in st.session_state.chat_history:
        if role == "user":
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Assistant:** {text}")

    question = st.text_input("Type your question here (e.g., 'How can I save more each month?')")

    if st.button("Ask") and question:
        # Retrieval
        if index is not None and chunks:
            retrieved = retrieve_topk(question, index, chunks, k=3)
            context = "\n\n".join(retrieved)
        else:
            context = ""

        # generate answer with persona and retrieved context
        response = generate_answer_from_context(question, context or "No uploaded documents. Use general knowledge.", persona)
        # append to chat history
        st.session_state.chat_history.append(("user", question))
        st.session_state.chat_history.append(("assistant", response))
        st.experimental_rerun()

    st.markdown("---")
    st.markdown("**Note:** This assistant gives general guidance and educational financial information. This is not legal, tax, or investment advice. For personalized high-stakes decisions consult a licensed professional.")

# ----------------------
# Documents & Export tab
# ----------------------
with tabs[3]:
    st.header("Uploaded Documents & Indexing")
    if uploaded_files:
        st.write("Uploaded files:")
        for f in uploaded_files:
            st.write(f"- {f.name}")
        st.write(f"Indexed chunks: {len(chunks)}")
        if st.button("Show sample chunk (first)"):
            if chunks:
                st.code(chunks[0][:1000])
            else:
                st.write("No chunks to show.")
    else:
        st.write("No documents uploaded. Upload PDFs in the sidebar to allow the assistant to use your documents when answering.")

# ----------------------
# How to swap to IBM Watsonx (notes)
# ----------------------
st.sidebar.markdown("---")
st.sidebar.markdown("**Swap to IBM Watsonx (optional)**")
st.sidebar.markdown(
    "To use IBM Watsonx / Mixtral instead of the local generator, replace `generate_answer_from_context` and `generate_budget_summary_text` to call your Watsonx endpoint with API credentials (set as environment variables). Keep a fallback to the local model for development."
)
