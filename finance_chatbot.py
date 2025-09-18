import streamlit as st
from transformers import pipeline
from transformers import pipeline


# Load a free Hugging Face model for Q&A / text generation
qa_model = pipeline("text2text-generation", model="google/flan-t5-base")

# ----------------------------
# Helper functions
# ----------------------------
def generate_guidance(user_type, income, expenses, goal):
    prompt = f"""
    You are a financial advisor. 
    The user is a {user_type}.
    Monthly income: {income}
    Monthly expenses: {expenses}
    Goal: {goal}

    Provide personalized advice about savings, taxes, and investments.
    """
    return qa_model(prompt, max_length=200, do_sample=True)[0]["generated_text"]

def generate_budget_summary(income, expenses):
    savings = income - expenses
    summary = f"""
    💰 **Budget Summary**
    - Income: {income}
    - Expenses: {expenses}
    - Estimated Savings: {savings}

    Recommendation: Save at least 20% of income if possible.
    """
    return summary

def generate_spending_insights(expenses):
    if expenses > 0.8:
        return "⚠️ High spending detected! Try cutting down on non-essential items."
    elif expenses > 0.5:
        return "🙂 Spending is moderate. Consider allocating more to savings."
    else:
        return "✅ Excellent! Your spending is well-optimized."
    
def demographic_tone(user_type, message):
    if user_type == "Student":
        return f"📘 (Student-friendly) {message}"
    else:
        return f"💼 (Professional tone) {message}"

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="💸 Personal Finance Chatbot", page_icon="💸", layout="centered")

st.title("💸 Personal Finance Chatbot")
st.write("Your AI-powered financial guide for savings, budgeting, and smart spending.")

st.sidebar.header("User Details")
name = st.sidebar.text_input("Your Name")
user_type = st.sidebar.selectbox("User Type", ["Student", "Professional"])
income = st.sidebar.number_input("Monthly Income (₹)", min_value=0, step=1000)
expenses = st.sidebar.number_input("Monthly Expenses (₹)", min_value=0, step=1000)
goal = st.sidebar.text_area("Your Financial Goal (e.g., buy a laptop, save for retirement)")

if st.sidebar.button("Generate Insights"):
    if income > 0 and expenses > 0:
        st.subheader(f"👋 Hello {name}, here’s your personalized report:")

        # 1. Guidance
        advice = generate_guidance(user_type, income, expenses, goal)
        st.markdown("### 📌 Personalized Financial Guidance")
        st.write(demographic_tone(user_type, advice))

        # 2. Budget Summary
        st.markdown("### 📊 AI-Generated Budget Summary")
        st.info(generate_budget_summary(income, expenses))

        # 3. Spending Insights
        st.markdown("### 💡 Spending Insights & Suggestions")
        st.warning(generate_spending_insights(expenses / max(income, 1)))

        # 4. Conversational Q&A
        st.markdown("### 🤖 Ask me anything about your finances")
        user_query = st.text_input("Enter your financial question:")
        if user_query:
            response = qa_model(user_query, max_length=100)[0]["generated_text"]
            st.success(demographic_tone(user_type, response))
    else:
        st.error("⚠️ Please enter both income and expenses.")
