import os

import streamlit as st

from assistant import Library, prepare_reply
from attachments import MAX_FILES, MAX_MB, AttachmentError, read_attachment
from models import (
    CHAT_MODEL, EMBEDDING_MODEL, AssistantServiceError, GroqEngine, OllamaEngine, default_model,
    ollama_status,
)
from safety import EMERGENCY_MESSAGE

st.set_page_config(page_title="Healthcare Assistant", page_icon="🏥", layout="centered")
st.markdown(
    """<style>
    footer {visibility: hidden;}
    .block-container {max-width: 52rem; padding-top: 3.5rem; padding-bottom: 6rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #2D2F34;}
    </style>""",
    unsafe_allow_html=True,
)

ONLINE = "Online (Groq)"
EXAMPLES = [
    "What are the symptoms of dengue fever?",
    "How is tuberculosis spread?",
    "How is dehydration treated in children?",
    "I have had a headache since yesterday",
]
SUMMARISE = "Summarise the attached file and explain the key points in simple words."
AVATARS = {"user": "👤", "assistant": "🩺"}


@st.cache_resource(show_spinner="Loading the document library...")
def get_library() -> Library:
    return Library()


def groq_key() -> str:
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except FileNotFoundError:  # no secrets file on this computer
        key = ""
    for candidate in (str(key).strip(), os.getenv("GROQ_API_KEY", "").strip()):
        if candidate and not candidate.startswith("paste"):
            return candidate
    return ""


def show_details(message: dict) -> None:
    if message.get("crisis") or message.get("error"):
        return
    if message.get("passages"):
        with st.expander(f"PDF text used for this answer ({len(message['passages'])})"):
            for label, text in message["passages"]:
                st.markdown(f"**{label}**")
                st.text(text)
    else:
        st.caption("General health information, not from a PDF.")
    st.caption("Educational information only, not a diagnosis or personal treatment plan.")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        for name in message.get("files", []):
            st.caption(f"📎 {name}")
        if message.get("emergency"):
            st.error(EMERGENCY_MESSAGE)
        if message.get("error"):
            st.warning(message["content"])
            return
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_details(message)


messages = st.session_state.setdefault("messages", [])
attached = st.session_state.setdefault("attachments", {})
library = get_library()
key = groq_key()
status = ollama_status()

with st.sidebar:
    st.markdown("## 🏥 Healthcare Assistant")
    if st.button("➕ New chat", type="primary", width="stretch"):
        st.session_state.messages = []
        st.session_state.attachments = {}
        st.rerun()

    engine = None
    choices = ([ONLINE] if key else []) + status.chat_models
    if choices:
        start = 0 if key else choices.index(default_model(status.chat_models))
        choice = st.selectbox("Model", choices, index=start) if len(choices) > 1 else choices[0]
        engine = GroqEngine(key) if choice == ONLINE else OllamaEngine(choice)
        st.success("Online model ready" if engine.online else "Ollama connected", icon="✅")
        if not engine.online and not status.has_embeddings:
            st.warning(f"For better PDF search, run: `ollama pull {EMBEDDING_MODEL}`")
    else:
        if status.running:
            st.error(f"No chat model installed. Run: `ollama pull {CHAT_MODEL}`")
        else:
            st.error("No model available. Add a Groq API key (see README) or open Ollama.")
        st.button("Check again", width="stretch")

    if attached:
        st.markdown("### Your files in this chat")
        for name in list(attached):
            label, remove = st.columns([4, 1], vertical_alignment="center")
            label.caption(f"📎 {name} ({len(attached[name].pages)} pages)")
            if remove.button(":material/close:", type="tertiary", key=f"remove {name}", help=f"Remove {name}"):
                del attached[name]
                st.rerun()

    st.markdown("### Built-in documents")
    for name in library.files:
        st.caption(f"📄 {name}")

    if messages:
        st.download_button(
            "Download chat",
            "\n\n".join(
                f"{'You' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in messages
            ),
            file_name="health_chat.txt",
            width="stretch",
        )
    if engine and engine.online:
        st.caption(
            "🔒 Your questions and parts of your PDFs are sent to Groq to write the answers. "
            "Remove names and ID numbers from medical reports before attaching them."
        )
    st.caption("Your files and chat are cleared when you refresh or close this page.")
    st.caption("Built by **Impact Igniters** 🔥")

entry = st.chat_input(
    "Ask a health question, or attach PDFs and ask about them",
    accept_file="multiple",
    file_type=["pdf"],
    max_upload_size=MAX_MB,
)
question, new_files, problems = None, [], []
if entry:
    question = entry.text.strip()
    for file in entry.files:
        if len(attached) >= MAX_FILES and file.name not in attached:
            problems.append(f"{file.name} was not added. The limit is {MAX_FILES} files per chat.")
            continue
        try:
            with st.spinner(f"Reading {file.name}..."):
                attached[file.name] = read_attachment(file.name, file.getvalue())
        except AttachmentError as error:
            problems.append(str(error))
            continue
        new_files.append(file.name)
        empty = attached[file.name].unreadable
        if empty:
            problems.append(f"{file.name}: {empty} page(s) have no readable text and were skipped.")
    if not question and new_files:
        question = SUMMARISE

welcome = st.empty()
if not messages and not question:
    with welcome.container():
        st.markdown("# How can I help with your health?")
        st.markdown("Ask a question, or attach PDFs with the button in the message box.")
        for column, example in zip(st.columns(2) * 2, EXAMPLES):
            if column.button(example, width="stretch"):
                question = example
if question:
    welcome.empty()

for message in messages:
    show_message(message)

if question:
    history = list(messages)
    messages.append({"role": "user", "content": question, "files": new_files})
    show_message(messages[-1])
    result = {"role": "assistant", "content": ""}
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Searching the documents..."):
                reply = prepare_reply(
                    question, history, library, engine or OllamaEngine(), list(attached.values())
                )
            result |= {
                "emergency": reply.emergency,
                "crisis": reply.crisis,
                "passages": [(p.label, p.text) for p in reply.passages],
            }
            if reply.emergency:
                st.error(EMERGENCY_MESSAGE)
            if reply.warning and status.running:
                st.warning(reply.warning)
            with st.spinner("Thinking..."):
                first = next(reply.stream)

            def pieces():
                yield first
                yield from reply.stream

            result["content"] = st.write_stream(pieces())
        except AssistantServiceError as error:
            result |= {"content": str(error), "error": True}
    messages.append(result)

if question or new_files:
    st.session_state.problems = problems
    st.rerun()
for problem in problems or st.session_state.pop("problems", []):
    st.warning(problem)
