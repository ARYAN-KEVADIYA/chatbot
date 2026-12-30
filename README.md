# Streamlit API-free AI Chatbot

This project runs an open-source language model inside the Streamlit app process.
It does not call OpenAI, Gemini, or any paid inference API.

## Important: what "API-free" means here

- No third-party AI inference API or API key is used.
- Streamlit Cloud hosts the Python app and runs the model on its server.
- On first startup, the server downloads model files from Hugging Face. Therefore,
  the first deployment requires internet access.
- This is an online app, not an offline app on the visitor's laptop.
- The small SmolLM2 135M model is intended for a lightweight demo; answer quality
  is much lower than large ChatGPT-class models.
- Streamlit Community Cloud has limited RAM/CPU. If the model fails to load due
  to memory limits, use a larger Streamlit instance or a more aggressively
  quantized model/runtime.

## Run locally

Use Python 3.11.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run:
```bash
streamlit run app.py
```

The first run downloads the model weights. Keep an internet connection for that
initial download.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and this README.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose your repository and branch.
4. Set the main file path to `app.py`.
5. Deploy the app.
6. Wait for dependency installation and the first model download to finish.

No secrets or API keys are required.

## Files

- `app.py` — Streamlit chat UI and local model inference
- `requirements.txt` — Python dependencies
