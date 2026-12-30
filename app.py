import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

st.set_page_config(
    page_title="Offline AI Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 My Offline AI Chatbot")
st.caption("No OpenAI/Gemini API • Open-source model • Runs inside the Streamlit server")

@st.cache_resource(show_spinner="Downloading and loading the AI model (first launch may take a while)...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model

with st.sidebar:
    st.header("Settings")
    st.info("Model: SmolLM2 135M Instruct")
    st.caption("The model runs on the Streamlit server. No paid AI API is used.")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("Note: this is a small model. Answers may be less capable than ChatGPT.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask me something...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        tokenizer, model = load_model()

        # Keep a short context to reduce memory use.
        history = st.session_state.messages[-8:]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer clearly and politely. "
                    "Reply in the same language as the user when possible."
                ),
            }
        ]
        messages.extend(history)

        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                with torch.inference_mode():
                    output = model.generate(
                        input_ids,
                        max_new_tokens=160,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        repetition_penalty=1.08,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                new_tokens = output[0][input_ids.shape[-1]:]
                answer = tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True,
                ).strip()

                if not answer:
                    answer = "I couldn't generate a response. Please try again."
                st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

    except Exception as exc:
        st.error(
            "The model could not start or generate a reply. "
            "Check the app logs in Streamlit Cloud."
        )
        st.code(str(exc))
        st.info(
            "The first launch needs internet access to download model files. "
            "After the model is cached, it is loaded by the app server."
        )
