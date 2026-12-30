
import streamlit as st
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------- PAGE CONFIG ----------------

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

st.set_page_config(
    page_title="Nova AI",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- BLACK & WHITE DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    color-scheme: dark;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #000000;
    color: #ffffff;
}

/* Main content */
.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 120px;
}

/* Header */
header[data-testid="stHeader"] {
    background: #000000;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0a0a0a;
    border-right: 1px solid #242424;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 25px;
}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #d4d4d4;
}

/* Brand */
.brand {
    font-size: 25px;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -1px;
    padding: 10px 0 25px 0;
}

/* Buttons */
.stButton > button {
    width: 100%;
    background: #111111;
    color: #ffffff;
    border: 1px solid #333333;
    border-radius: 12px;
    min-height: 43px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #292929;
    border-color: #777777;
    color: white;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: 16px 8px;
    margin-bottom: 12px;
}

/* Message text */
[data-testid="stChatMessage"] p {
    color: #eeeeee;
    font-size: 15px;
    line-height: 1.8;
}

/* Chat input */
[data-testid="stChatInput"] {
    background: #111111;
    border: 1px solid #444444;
    border-radius: 18px;
    padding: 5px;
}

[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    font-size: 15px;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #777777 !important;
}

/* Input focus */
[data-testid="stChatInput"]:focus-within {
    border-color: #aaaaaa;
    box-shadow: 0 0 0 1px #aaaaaa;
}

/* Welcome */
.welcome {
    text-align: center;
    padding: 17vh 10px 35px 10px;
}

.welcome h1 {
    color: #ffffff;
    font-size: clamp(30px, 5vw, 43px);
    font-weight: 600;
    letter-spacing: -2px;
    margin-bottom: 12px;
}

.welcome p {
    color: #888888;
    font-size: 15px;
}

/* Divider */
hr {
    border-color: #252525 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #555555;
    font-size: 11px;
    padding-top: 30px;
}

/* Hide Streamlit extras */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADER ----------------

@st.cache_resource(show_spinner="Loading AI model...")
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )

    model.eval()

    return tokenizer, model


# ---------------- ENGLISH FILTER ----------------

def is_english(text):

    non_english = re.search(
        r"[\u0900-\u097F\u0980-\u09FF\u0A80-\u0AFF"
        r"\u0B80-\u0BFF\u0C00-\u0C7F"
        r"\u0E00-\u0E7F\u0600-\u06FF]",
        text
    )

    return non_english is None


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown(
        '<div class="brand">◉ Nova AI</div>',
        unsafe_allow_html=True
    )

    if st.button("＋  New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown("---")

    st.caption("PERSONAL")

    st.markdown("◉  AI Assistant")

    st.markdown("---")

    st.caption("Powered by open-source AI")


# ---------------- MAIN HEADER ----------------

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome">
        <h1>What can I help with?</h1>
        <p>Ask anything. Let's get started.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- CHAT HISTORY ----------------

for msg in st.session_state.messages:

    if msg["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(msg["content"])

    else:
        with st.chat_message("assistant", avatar="◉"):
            st.markdown(msg["content"])


# ---------------- INPUT ----------------

prompt = st.chat_input("Message Nova AI...")


if prompt:
    st.session_state.pending_prompt = prompt


# ---------------- AI RESPONSE ----------------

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
            "You are Nova AI, a helpful assistant. "
            "Always answer in English only. "
            "Never use Hindi, Gujarati or any other language. "
            "Give clear, useful and polite answers."
        )

        history = st.session_state.messages[-8:]

        messages = [
            {"role": "system", "content": system_prompt}
        ] + history

        answer = ""

        with st.chat_message("assistant", avatar="◉"):

            with st.spinner("Thinking..."):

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
                            max_new_tokens=160,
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
                        "answer. Please try again."
                    )

                st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:

        st.error("Something went wrong.")
        st.code(str(e))


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    NOVA AI · SIMPLE. SMART. MINIMAL.
</div>
""", unsafe_allow_html=True)
