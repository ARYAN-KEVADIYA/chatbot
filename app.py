
import streamlit as st
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------- CONFIG ----------------

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

st.set_page_config(
    page_title="Nova AI Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1020;
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 950px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p {
    color: #f8fafc;
}

.hero {
    text-align: center;
    padding: 45px 15px 30px 15px;
}

.hero-icon {
    font-size: 55px;
    margin-bottom: 10px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 8px;
}

.hero p {
    color: #94a3b8;
    font-size: 15px;
}

.info-card {
    background: #151f33;
    border: 1px solid #2b3a52;
    border-radius: 16px;
    padding: 18px;
    margin: 12px 0;
    color: #dbeafe;
}

.info-card h4 {
    color: #ffffff;
    margin: 0 0 8px 0;
}

[data-testid="stChatMessage"] {
    background: #151f33;
    border: 1px solid #26364f;
    border-radius: 18px;
    padding: 15px;
    margin-bottom: 14px;
}

[data-testid="stChatInput"] {
    border: 1px solid #334155;
    border-radius: 18px;
    background: #151f33;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

.stButton > button {
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 12px;
    min-height: 45px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #334155;
    border-color: #60a5fa;
    color: white;
}

.status {
    background: #102c26;
    border: 1px solid #1d5b48;
    border-radius: 12px;
    padding: 12px;
    color: #86efac;
    font-size: 13px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 20px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

@st.cache_resource(show_spinner="Loading Nova AI model...")
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )

    model.eval()

    return tokenizer, model


# ---------------- LANGUAGE CHECK ----------------

def is_english(text):

    non_english = re.search(
        r"[\u0900-\u097F\u0980-\u09FF\u0A80-\u0AFF"
        r"\u0B80-\u0BFF\u0C00-\u0C7F"
        r"\u0E00-\u0E7F\u0600-\u06FF]",
        text
    )

    return non_english is None


# ---------------- SESSION ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🤖 Nova AI")

    st.markdown("---")

    st.markdown("### Your AI Assistant")

    st.markdown("""
    <div class="status">
    ● AI Assistant Ready<br>
    🌐 English Language Mode<br>
    🆓 Free Open-Source Model
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown("### About")

    st.caption(
        "Nova AI is powered by SmolLM2-135M-Instruct. "
        "It runs without a paid AI API."
    )

    st.markdown("---")

    st.caption("Model: SmolLM2 135M")
    st.caption("Language: English only")
    st.caption("Version: 1.0")


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="hero-icon">🤖</div>
    <h1>Nova AI Assistant</h1>
    <p>Your smart AI companion. Ask anything and get helpful answers.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- WELCOME SCREEN ----------------

if not st.session_state.messages:

    st.markdown("""
    <div class="info-card">
        <h4>👋 Welcome to Nova AI!</h4>
        I'm ready to help you with learning, coding, writing,
        general knowledge and everyday questions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ✨ Try asking")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📚 Explain artificial intelligence", use_container_width=True):
            st.session_state.pending_prompt = "Explain artificial intelligence in simple English."

        if st.button("💻 Teach me Python", use_container_width=True):
            st.session_state.pending_prompt = "Teach me Python programming for beginners."

    with col2:
        if st.button("🌍 Tell me an interesting fact", use_container_width=True):
            st.session_state.pending_prompt = "Tell me an interesting fact."

        if st.button("✍️ Help me write an email", use_container_width=True):
            st.session_state.pending_prompt = "Help me write a professional email."


# ---------------- CHAT HISTORY ----------------

for msg in st.session_state.messages:

    avatar = "🤖" if msg["role"] == "assistant" else "👤"

    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])


# ---------------- CHAT INPUT ----------------

prompt = st.chat_input("Message Nova AI...")

if prompt:
    st.session_state.pending_prompt = prompt


# ---------------- GENERATE RESPONSE ----------------

if st.session_state.pending_prompt:

    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    try:

        tokenizer, model = load_model()

        system_prompt = (
            "You are Nova AI, a helpful and friendly assistant. "
            "ALWAYS answer in English only. "
            "Never use Hindi, Gujarati, or any other language. "
            "If the user writes in another language, understand "
            "the question and answer only in clear English. "
            "Be helpful, accurate and polite."
        )

        history = st.session_state.messages[-8:]

        messages = [
            {"role": "system", "content": system_prompt}
        ] + history

        answer = ""

        with st.chat_message("assistant", avatar="🤖"):

            with st.spinner("Nova AI is thinking..."):

                for attempt in range(2):

                    input_ids = tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_tensors="pt"
                    )

                    with torch.inference_mode():

                        output = model.generate(
                            input_ids,
                            max_new_tokens=120,
                            do_sample=False,
                            repetition_penalty=1.1,
                            pad_token_id=tokenizer.eos_token_id
                        )

                    new_tokens = output[0][input_ids.shape[-1]:]

                    answer = tokenizer.decode(
                        new_tokens,
                        skip_special_tokens=True
                    ).strip()

                    if answer and is_english(answer):
                        break

                    messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    messages.append({
                        "role": "user",
                        "content": "Please answer again in English only."
                    })

                if not answer or not is_english(answer):
                    answer = (
                        "Sorry, I couldn't generate a proper English "
                        "answer. Please try asking again."
                    )

                st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:

        st.error("Nova AI encountered an error.")

        st.code(str(e))


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Powered by open-source AI · Made with Streamlit ❤️
</div>
""", unsafe_allow_html=True)
