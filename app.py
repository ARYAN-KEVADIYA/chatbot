
import streamlit as st
import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"

st.set_page_config(
    page_title="My AI Chatbot",
    page_icon="🤖"
)

st.title("🤖 My AI Chatbot")
st.caption("Free AI Chatbot | English Only")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32
    )
    model.eval()
    return tokenizer, model


def is_english(text):
    # Reject Devanagari and other common non-Latin scripts
    non_english = re.search(
        r"[\u0900-\u097F\u0980-\u09FF\u0A80-\u0AFF"
        r"\u0B80-\u0BFF\u0C00-\u0C7F"
        r"\u0E00-\u0E7F\u0600-\u06FF]",
        text
    )
    return non_english is None


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("Settings")
    st.info("Language: English only")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


prompt = st.chat_input("Ask me anything...")


if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        tokenizer, model = load_model()

        system_prompt = (
            "You are an English-only AI assistant. "
            "Always answer in simple, correct English. "
            "Never write Hindi, Gujarati, or any other language. "
            "If the user writes in another language, understand "
            "their question and answer only in English."
        )

        history = st.session_state.messages[-8:]

        messages = [
            {"role": "system", "content": system_prompt}
        ] + history

        answer = ""

        with st.chat_message("assistant"):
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
                        "content": (
                            "Your previous answer was not in English. "
                            "Answer again using English only."
                        )
                    })

                if not answer or not is_english(answer):
                    answer = (
                        "Sorry, I could not generate a proper "
                        "English answer. Please try again."
                    )

                st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

    except Exception as e:
        st.error("Something went wrong.")
        st.code(str(e))
