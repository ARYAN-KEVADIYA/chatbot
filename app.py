
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

st.set_page_config(
    page_title="My AI Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 My AI Chatbot")
st.caption("Free AI Chatbot | No OpenAI or Gemini API")

# Load AI model
@st.cache_resource(show_spinner="Loading AI model... Please wait.")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )

    model.eval()
    return tokenizer, model


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.info("Model: SmolLM2 135M Instruct")
    st.write("Free AI model. No paid API required.")

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    st.caption("This chatbot always replies in English.")


# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# User input
prompt = st.chat_input("Ask me anything...")


if prompt:

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        tokenizer, model = load_model()

        history = st.session_state.messages[-8:]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "You must ALWAYS reply in English only. "
                    "Even if the user writes in Gujarati, Hindi, "
                    "or any other language, your response must "
                    "always be in English. Never use another language. "
                    "Give clear, helpful and polite answers."
                )
            }
        ]

        messages.extend(history)

        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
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
                        pad_token_id=tokenizer.eos_token_id
                    )

                new_tokens = output[0][input_ids.shape[-1]:]

                answer = tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True
                ).strip()

                if not answer:
                    answer = "Please try asking another question."

                st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

    except Exception as exc:

        st.error("AI model could not start or generate a reply.")

        st.code(str(exc))

        st.info(
            "The first launch needs internet access to download "
            "the AI model. Please check Streamlit Cloud logs "
            "if the error continues."
        )
