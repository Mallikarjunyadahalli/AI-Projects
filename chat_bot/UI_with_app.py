"""GreenChat: a WhatsApp-style Streamlit UI with memory.

Run with:  streamlit run app.py
"""
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from prompts import prompt_message

MODEL_NAME = "openai/gpt-oss-20b"
HISTORY_FILE = Path(__file__).with_name("chat_history.json")
MEMORY_LIMIT = 20  # how many past messages the model gets to see

st.set_page_config(page_title="GreenChat", page_icon="🌿", layout="centered")


# ---------------------------------------------------------------- Styling
def leaf_pattern() -> str:
    """A faint leaf wallpaper, like the WhatsApp chat background."""
    return (
        "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E"
        "%3Cg fill='%23128C7E' fill-opacity='0.07'%3E"
        "%3Cpath d='M20 30C20 16 34 10 46 12C46 26 36 36 20 30Z'/%3E"
        "%3Cpath d='M82 92C70 84 70 70 78 62C90 70 92 82 82 92Z'/%3E"
        "%3Ccircle cx='92' cy='24' r='3'/%3E%3Ccircle cx='28' cy='88' r='4'/%3E"
        "%3C/g%3E%3C/svg%3E\")"
    )


st.markdown(
    f"""
<style>
.stApp {{ background-color: #e7f3e8; background-image: {leaf_pattern()}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 820px; padding-top: 3.5rem; padding-bottom: 1rem; }}

/* Top bar */
[data-testid="stElementContainer"]:has(.topbar) {{ position: sticky; top: 3.5rem; z-index: 50; margin-bottom: .75rem; }}
.topbar {{
    display: flex; align-items: center; gap: 14px;
    padding: 12px 18px; border-radius: 18px;
    background: linear-gradient(135deg, #075E54, #128C7E 60%, #25a06f);
    box-shadow: 0 8px 22px rgba(7, 94, 84, .28);
}}
.avatar {{
    width: 46px; height: 46px; border-radius: 50%; background: #dcf8c6;
    display: flex; align-items: center; justify-content: center; font-size: 24px;
}}
.title {{ color: #fff; font-weight: 700; font-size: 1.15rem; line-height: 1.2; }}
.status {{ color: #d6f5df; font-size: .82rem; }}
.status b {{ color: #7dff9b; }}

/* Chat bubbles */
[class*="st-key-user_"], [class*="st-key-bot_"] {{
    width: fit-content !important; max-width: 78%;
    padding: 9px 14px 6px; gap: 2px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, .14);
    animation: pop .22s ease-out;
}}
[class*="st-key-user_"] {{
    margin-left: auto; background: #d3f5bc; border-radius: 16px 4px 16px 16px;
}}
[class*="st-key-bot_"] {{
    margin-right: auto; background: #ffffff; border-radius: 4px 16px 16px 16px;
}}
[class*="st-key-user_"] :is(p, li, h1, h2, h3, h4, td, th, strong),
[class*="st-key-bot_"] :is(p, li, h1, h2, h3, h4, td, th, strong) {{ color: #10231c; }}
[class*="st-key-user_"] p, [class*="st-key-bot_"] p {{ margin-bottom: .25rem; }}
[class*="st-key-user_"] [data-testid="stMarkdownContainer"],
[class*="st-key-bot_"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
.meta {{ text-align: right; font-size: .68rem; color: #6b8078; }}
.tick {{ color: #34b7f1; font-weight: 700; margin-left: 3px; }}

/* Typing dots */
.typing span {{
    display: inline-block; width: 8px; height: 8px; margin: 0 2px;
    border-radius: 50%; background: #128C7E; animation: blink 1.2s infinite;
}}
.typing span:nth-child(2) {{ animation-delay: .2s; }}
.typing span:nth-child(3) {{ animation-delay: .4s; }}
@keyframes blink {{ 0%, 80%, 100% {{ opacity: .25; }} 40% {{ opacity: 1; }} }}
@keyframes pop {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}

.chip {{
    width: fit-content; margin: 4px auto; padding: 5px 14px; border-radius: 10px;
    background: #fff6cf; color: #5c5327; font-size: .78rem; text-align: center;
}}

/* Input bar */
[data-testid="stBottom"], [data-testid="stBottom"] > div {{ background: transparent; }}
[data-testid="stChatInput"] > div {{
    background: #fff; border: 2px solid #25a06f; border-radius: 28px;
}}
[data-testid="stChatInput"] > div:focus-within {{ border-color: #075E54; }}
[data-testid="stChatInput"] textarea {{ color: #10231c; caret-color: #128C7E; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0b3d2e, #075E54); }}
section[data-testid="stSidebar"] :is(h1, h2, h3, p, label, [data-testid="stMetricValue"]) {{ color: #eafff0; }}
section[data-testid="stSidebar"] button {{
    background: #25a06f; border: none; border-radius: 12px; width: 100%;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- Memory
def load_history() -> list:
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_history(history: list) -> None:
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def build_messages(history: list, question: str) -> list:
    """Combine your prompt from prompts.py with the earlier conversation."""
    prompt = prompt_message(user_prompt=HumanMessage(question))

    # prompt_message may return a list, a prompt value, a single message or text
    if hasattr(prompt, "to_messages"):
        prompt = prompt.to_messages()
    elif isinstance(prompt, str):
        prompt = [HumanMessage(prompt)]
    elif not isinstance(prompt, (list, tuple)):
        prompt = [prompt]
    prompt = list(prompt)

    past = [
        HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
        for m in history[-MEMORY_LIMIT:]
    ]

    # Order: system instructions, then memory, then the new question
    system = [m for m in prompt if isinstance(m, SystemMessage)]
    rest = [m for m in prompt if not isinstance(m, SystemMessage)]
    return system + past + rest


@st.cache_resource
def get_llm() -> ChatGroq:
    return ChatGroq(model=MODEL_NAME)


# ---------------------------------------------------------------- UI helpers
def meta(time: str, is_user: bool) -> None:
    tick = '<span class="tick">✓✓</span>' if is_user else ""
    st.markdown(f'<div class="meta">{time}{tick}</div>', unsafe_allow_html=True)


def bubble(index: int, message: dict) -> None:
    is_user = message["role"] == "user"
    with st.container(key=f"{'user' if is_user else 'bot'}_{index}"):
        st.markdown(message["content"])
        meta(message["time"], is_user)


def now() -> str:
    return datetime.now().strftime("%I:%M %p")


# ---------------------------------------------------------------- App
if "history" not in st.session_state:
    st.session_state.history = load_history()
history = st.session_state.history

with st.sidebar:
    st.header("🌿 GreenChat")
    st.caption(f"Model: {MODEL_NAME}")
    st.metric("Messages in memory", min(len(history), MEMORY_LIMIT))
    if st.button("🗑️ Clear chat"):
        history.clear()
        save_history(history)
        st.rerun()
    st.download_button(
        "⬇️ Download chat",
        data="\n\n".join(f"[{m['time']}] {m['role']}: {m['content']}" for m in history),
        file_name="chat.txt",
        disabled=not history,
    )

st.markdown(
    '<div class="topbar"><div class="avatar">🌿</div><div>'
    '<div class="title">GreenChat Assistant</div>'
    '<div class="status"><b>●</b> online</div></div></div>',
    unsafe_allow_html=True,
)

if not history:
    st.markdown('<div class="chip">👋 Say hello! I remember what we talk about.</div>',
                unsafe_allow_html=True)

for i, message in enumerate(history):
    bubble(i, message)

if question := st.chat_input("Ask Anything...."):
    user_message = {"role": "user", "content": question, "time": now()}
    bubble(len(history), user_message)

    with st.container(key=f"bot_{len(history) + 1}"):
        placeholder = st.empty()
        placeholder.markdown('<div class="typing"><span></span><span></span><span></span></div>',
                             unsafe_allow_html=True)
        answer = ""
        try:
            for chunk in get_llm().stream(build_messages(history, question)):
                answer += chunk.content
                if answer:
                    placeholder.markdown(answer + " ▌")
            if not answer:
                raise ValueError("The model returned an empty answer.")
        except Exception as error:
            placeholder.error(f"Could not get an answer: {error}")
        else:
            placeholder.markdown(answer)
            reply_time = now()
            meta(reply_time, is_user=False)
            history.extend([user_message, {"role": "assistant", "content": answer, "time": reply_time}])
            save_history(history)
            st.rerun()  # refresh the memory counter in the sidebar