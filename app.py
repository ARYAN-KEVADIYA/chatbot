
import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# -------------------------------
# APP CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="My AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

# CPU configuration
torch.set_num_threads(2)

# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
.main-title {
    text-align: center;
    color: #60a5fa;
    font-size: 36px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #9ca3af;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------

st.markdown(
    '<div class="main-title">🤖 My AI Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Free AI Assistant | No API Required</div>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------
# LOAD AI MODEL
# -------------------------------

@st.cache_resource(show_spinner=False)
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


# -------------------------------
# SESSION STATE
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------
# SIDEBAR
# -------------------------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.success("API: Not Required")

    st.write("AI Model: SmolLM2 135M")
    st.write("Runtime: CPU")
    st.write("Hosting: Streamlit Cloud")

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Your AI model runs on the app server.")

# -------------------------------
# DISPLAY CHAT HISTORY
# -------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -------------------------------
# GENERATE AI RESPONSE
# -------------------------------

def generate_response(user_messages):

    tokenizer, model = load_model()

    conversation = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant. "
                "Answer clearly and politely. "
                "Use the same language as the user. "
                "You can answer in Gujarati, Hindi and English."
            )
        }
    ]

    conversation.extend(user_messages[-8:])

    input_ids = tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():

        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=160,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id
        )

    new_tokens = output[
        0, input_ids.shape[-1]:
    ]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

    if not answer:
        answer = "Sorry, please ask your question again."

    return answer


# -------------------------------
# CHAT INPUT
# -------------------------------

user_input = st.chat_input(
    "Ask me anything..."
)

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        with st.spinner("🤖 AI is thinking..."):

            try:

                response = generate_response(
                    st.session_state.messages
                )

                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as error:

                st.error("AI Model Error!")

                st.exception(error)

                st.info(
                    "Please check the Streamlit Cloud logs. "
                    "The first launch requires internet "
                    "to download the model."
                )
