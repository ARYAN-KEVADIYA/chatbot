
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Chat",
    page_icon="",
    layout="centered"
)

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"


# ---------------- LOAD MODEL ----------------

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

    h1, h2, h3, p {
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
        background: #151515;
        border: 1px solid #444444;
        border-radius: 18px;
    }

    [data-testid="stChatInput"] textarea {
        color: #ffffff !important;
    }

    [data-testid="stChatInput"] button {
        background: #ffffff !important;
        color: #000000 !important;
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

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## AI Chat")
    st.markdown("---")

    if st.button("＋ New Chat", use_container_width=True):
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
                "You are a helpful and intelligent AI assistant. "
                "Always respond in clear English. "
                "Understand the user's question carefully. "
                "Give relevant, accurate and useful answers. "
                "Keep answers easy to understand. "
                "If you do not know something, say so honestly. "
                "Never give unrelated answers."
            )
        }
    ]

    # Keep recent conversation only
    for msg in st.session_state.messages[-4:]:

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
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            use_cache=True,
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
        raise RuntimeError("The model generated an empty response.")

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

            except Exception as error:

                st.error("AI model error:")
                st.exception(error)

    st.rerun()
