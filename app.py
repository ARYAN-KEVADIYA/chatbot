
import streamlit as st
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- CONFIG ----------------

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

st.set_page_config(
    page_title="Nova AI",
    page_icon="N",
    layout="wide"
)

# ---------------- BLACK AND WHITE UI ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #000000;
    color: #ffffff;
}

header[data-testid="stHeader"] {
    background: #000000;
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 120px;
}

[data-testid="stSidebar"] {
    background: #0a0a0a;
    border-right: 1px solid #262626;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #dddddd;
}

.brand {
    font-size: 26px;
    font-weight: 700;
    color: white;
    padding: 10px 0 25px;
}

.stButton > button {
    width: 100%;
    background: #111111;
    color: white;
    border: 1px solid #333333;
    border-radius: 12px;
    min-height: 43px;
}

.stButton > button:hover {
    background: #292929;
    border-color: #888888;
    color: white;
}

[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: 18px 8px;
}

[data-testid="stChatMessageAvatar"] {
    display: none !important;
}

[data-testid="stChatMessage"] p {
    color: #eeeeee;
    font-size: 15px;
    line-height: 1.8;
}

[data-testid="stChatInput"] {
    background: #111111;
    border: 1px solid #444444;
    border-radius: 18px;
}

[data-testid="stChatInput"] textarea {
    color: white !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #777777 !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #aaaaaa;
}

.welcome {
    text-align: center;
    padding: 17vh 10px 35px;
}

.welcome h1 {
    color: white;
    font-size: clamp(30px, 5vw, 43px);
    font-weight: 600;
    letter-spacing: -2px;
}

.welcome p {
    color: #888888;
}

hr {
    border-color: #252525 !important;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource(show_spinner="Loading Qwen AI model. First launch may take a while...")

def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )

    model.eval()

    return tokenizer, model


# ---------------- LANGUAGE FILTER ----------------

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


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown(
        '<div class="brand">Nova AI</div>',
        unsafe_allow_html=True
    )

    if st.button("+ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("AI Assistant")


# ---------------- WELCOME ----------------

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome">
        <h1>What can I help with?</h1>
        <p>Ask anything. Let's get started.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- CHAT HISTORY ----------------

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ---------------- CHAT INPUT ----------------

prompt = st.chat_input("Message Nova AI...")


# ---------------- GENERATE ANSWER ----------------

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    try:

        tokenizer, model = load_model()

        system_prompt = """
You are Nova AI, an intelligent, knowledgeable and practical AI assistant.

IMPORTANT RULES:

1. ALWAYS respond in English only.
2. Understand exactly what the user is asking.
3. Answer the actual question directly.
4. Never give unrelated answers.
5. Never say generic sentences like:
   "I will do my best to help."
   "That's correct."
   "I can help you with that."
   Instead, provide the actual information.
6. Give clear explanations with useful details.
7. For definitions, explain what something is and how it works.
8. For technical questions, explain the purpose, working process
   and practical uses.
9. For business questions, provide practical suggestions.
10. For mathematical questions, solve the problem step by step.
11. If a question is unclear, ask a short clarification question.
12. Do not invent facts. Admit when you do not know something.
13. Keep simple answers short and complex answers detailed.

Example:

User: What is an embroidery machine?

Assistant: An embroidery machine is a specialized machine
used to stitch decorative designs, names, logos and patterns
onto fabric using thread. It is commonly used in clothing
manufacturing, fashion businesses and customized products.

Always focus on answering the user's actual question.
"""

        # Keep recent conversation
        history = st.session_state.messages[-8:]

        messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ] + history

        with st.chat_message("assistant"):

            with st.spinner("Nova AI is thinking..."):

                input_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                )

                with torch.inference_mode():

                    output = model.generate(
                        input_ids,
                        max_new_tokens=250,
                        do_sample=False,
                        repetition_penalty=1.08,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )

                new_tokens = output[0][input_ids.shape[-1]:]

                answer = tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True
                ).strip()

                # English language validation
                if not answer or not is_english(answer):

                    answer = (
                        "Sorry, I couldn't generate a clear English "
                        "answer. Please rephrase your question."
                    )

                st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:

        st.error("AI model could not generate a response.")
        st.code(str(e))


