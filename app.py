
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Chat",
    page_icon="",
    layout="centered"
)

# ---------------- MODEL ----------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    )

    model.eval()
    return tokenizer, model


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
    #MainMenu, footer, header {
        visibility: hidden;
    }

    .stApp {
        background: #080808;
        color: #ffffff;
    }

    [data-testid="stSidebar"] {
        background: #111111;
        border-right: 1px solid #292929;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 7rem;
    }

    h1, h2, h3, p, label {
        color: #ffffff !important;
    }

    .welcome {
        text-align: center;
        padding-top: 110px;
        padding-bottom: 35px;
    }

    .welcome h1 {
        font-size: 38px;
        font-weight: 600;
        letter-spacing: -1px;
    }

    .welcome p {
        color: #999999 !important;
        font-size: 15px;
    }

    [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        padding: 15px 5px;
    }

    [data-testid="stChatInput"] {
        border: 1px solid #444444;
        border-radius: 18px;
        background: #151515;
    }

    [data-testid="stChatInput"] textarea {
        color: white !important;
    }

    [data-testid="stChatInput"] button {
        background: white !important;
        color: black !important;
        border-radius: 50%;
    }

    .stButton button {
        background: #ffffff;
        color: #000000;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }

    .stButton button:hover {
        background: #dddddd;
        color: #000000;
    }

    [data-testid="stSpinner"] {
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## AI Chat")
    st.markdown("---")

    if st.button("＋  New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------- CHAT HISTORY ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- WELCOME SCREEN ----------------

if not st.session_state.messages:
    st.markdown("""
        <div class="welcome">
            <h1>What can I help with?</h1>
            <p>Ask anything. Let's figure it out together.</p>
        </div>
    """, unsafe_allow_html=True)


# ---------------- DISPLAY MESSAGES ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- GENERATE RESPONSE ----------------

def generate_response(user_prompt):
    tokenizer, model = load_model()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful, intelligent AI assistant. "
                "Always respond in clear English. "
                "Understand the user's question carefully. "
                "Give relevant, accurate and useful answers. "
                "If you do not know something, say so honestly. "
                "Do not give unrelated answers."
            )
        }
    ]

    # Include recent conversation history
    for msg in st.session_state.messages[-8:]:
        messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    messages.append({
        "role": "user",
        "content": user_prompt
    })

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    if not answer:
        raise RuntimeError("The model returned an empty response.")

    return answer


# ---------------- CHAT INPUT ----------------

user_prompt = st.chat_input("Message AI...")

if user_prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = generate_response(user_prompt)
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error("AI model error:")
                st.exception(e)

    st.rerun()
