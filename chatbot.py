import os
from dotenv import load_dotenv
import streamlit as st

# LangChain message types & models
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatOllama


# =========================
# Boot
# =========================
load_dotenv()  # reads .env in this folder

st.set_page_config(page_title="💬 Multi-Model Chatbot", page_icon="🤖", layout="centered")
st.title("💬 Multi-Model Chatbot")

SYSTEM_PROMPT = "You are a helpful, concise assistant."

# Exact lists requested (note the Ollama item is only Gemma 2B)
PROVIDERS = {
    "OpenAI": ["gpt-3.5-turbo", "gpt-4.1"],
    "Gemini": ["gemini-2.5-pro", "gemini-2.5-flash"],
    "Groq":   ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    # Ollama model tag that exists on most installs is "gemma:2b".
    # If you explicitly pulled "gemma2:2b-instruct", change the string below.
    "Ollama": ["gemma:2b"],
}


# =========================
# Helpers
# =========================
def conv_key(provider: str, model: str) -> str:
    return f"{provider}::{model}"

def ensure_history(key: str):
    if "histories" not in st.session_state:
        st.session_state.histories = {}
    if key not in st.session_state.histories:
        st.session_state.histories[key] = [{"role": "system", "content": SYSTEM_PROMPT}]

def dicts_to_lc_messages(history_dicts):
    msgs = []
    for m in history_dicts:
        role, content = m["role"], m["content"]
        if role == "system":
            msgs.append(SystemMessage(content))
        elif role == "user":
            msgs.append(HumanMessage(content))
        elif role == "assistant":
            msgs.append(AIMessage(content))
    return msgs

def build_model(provider: str, model: str, temperature: float = 0.2):
    """
    Instantiate the selected provider/model.
    API keys are read from environment variables only (no UI).
    """
    if provider == "OpenAI":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("Missing OPENAI_API_KEY in .env")
        return ChatOpenAI(model=model, temperature=temperature, api_key=key)

    if provider == "Gemini":
        key = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY in .env")
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, api_key=key)

    if provider == "Groq":
        key = os.getenv("GROQ_API_KEY", "")
        if not key:
            raise RuntimeError("Missing GROQ_API_KEY in .env")
        return ChatGroq(model=model, temperature=temperature, groq_api_key=key)

    if provider == "Ollama":
        base_url = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        # Gentle defaults so laptops don't freeze
        return ChatOllama(
            model=model, base_url=base_url, temperature=temperature,
            model_kwargs={"num_ctx": 512, "num_predict": 256, "num_batch": 1}
        )

    raise ValueError(f"Unknown provider: {provider}")


# =========================
# Sidebar (no API keys shown)
# =========================
with st.sidebar:
    st.subheader("Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
    clear = st.button("🧹 Clear Conversation")
    st.caption("Keys are read from .env. For Ollama, ensure the server is running and the model is pulled.")


# =========================
# Main controls
# =========================
c1, c2 = st.columns([1.3, 1.3])
with c1:
    provider = st.selectbox("Provider", list(PROVIDERS.keys()), index=0)
with c2:
    model = st.selectbox("Model", PROVIDERS[provider], index=0)

k = conv_key(provider, model)
ensure_history(k)

if clear:
    st.session_state.histories[k] = [{"role": "system", "content": SYSTEM_PROMPT}]
    st.rerun()

# Render existing turns
for m in st.session_state.histories[k]:
    if m["role"] in ("user", "assistant"):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

# Chat input
user_msg = st.chat_input("Type your message…")
if user_msg:
    st.session_state.histories[k].append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    try:
        llm = build_model(provider, model, temperature=temperature)
        lc_msgs = dicts_to_lc_messages(st.session_state.histories[k])

        with st.chat_message("assistant"):
            with st.spinner(f"Calling {provider} • {model}…"):
                resp = llm.invoke(lc_msgs)
            answer = getattr(resp, "content", str(resp))
            st.markdown(answer)

        st.session_state.histories[k].append({"role": "assistant", "content": answer})

    except Exception as e:
        err = f"⚠️ {type(e).__name__}: {e}"
        with st.chat_message("assistant"):
            st.error(err)
        st.session_state.histories[k].append({"role": "assistant", "content": err})
