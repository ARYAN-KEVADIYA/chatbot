
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

st.set_page_config(
    page_title="AI Chat",
    layout="centered"
)

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"

# Keep the model cached to avoid loading it on every message
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False
    )

    model.eval()
    return tokenizer, model


# ---------------- DESIGN ----------------

st.markdown("""
<style>
    #MainMenu, footer, header {
        visibility: hidden;
    }

    .stApp {
        background: #080808;
        color: white;
    }

    [data-testid="stSidebar"] {
        background: #111111;
        border-right: 1px solid #292929;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }

    h1, h2, h3, p {
        color: white !important;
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
    }

    [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
    }

    [data-testid="stChatInput"] {
        background: #151515;
        border: 1px solid #444444;
        border-radius: 18px;
    }

    [data-testid="stChatInput"] textarea {
        color: white !important;
    }

    [data-testid="stChatInput"] button {
        background: white !important;
        color: black !important;
    }

    .stButton button {
        background: white;
        color: black;
        border: none;
        border-radius: 10px;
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


# ---------------- WELCOME ----------------

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome">
        <h1>What can I help with?</h1>
        <p>Ask anything. Let's figure it out together.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- DISPLAY CHAT ----------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- AI RESPONSE ----------------

def generate_response(question):
    tokenizer, model = load_model()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant. "
                "Always answer in clear English. "
                "Understand the question before answering. "
                "Give relevant and useful answers. "
                "Never make up information. "
                "If you do not know, say so."
            )
        }
    ]

    # Keep only the last 4 conversation messages
    for item in st.session_state.messages[-4:]:
        messages.append({
            "role": item["role"],
            "content": item["content"]
        })

    messages.append({
        "role": "user",
        "content": question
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

    answer_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True
    ).strip()

    if not answer:
        raise RuntimeError("The model generated an empty response.")

    return answer


# ---------------- CHAT INPUT ----------------

question = st.chat_input("Message AI...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = generate_response(question)

                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as error:
                st.error("AI model error:")
                st.exception(error)

    st.rerun()
