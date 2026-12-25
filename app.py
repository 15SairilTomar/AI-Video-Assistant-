import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  

import streamlit as st

from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import ask_question, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import process_input

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="centered")


def run_pipeline(source: str, status) -> dict:
    def step(message: str):
        status.update(label=message)
        status.write(message)

    step("Processing audio")
    # the chunk files only exist inside this block
    with process_input(source) as chunks:
        step("Transcribing")
        transcript = transcribe_all(chunks)

    step("Writing title and summary")
    title = generate_title(transcript)
    summary = summarize(transcript)

    step("Extracting action items, decisions and questions")
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)

    step("Preparing chat")
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain,
    }


def show(content):
    """Render a string or a list returned by the LLM helpers."""
    if not content:
        st.caption("Nothing found in this video.")
    elif isinstance(content, list):
        st.markdown("\n".join(f"- {item}" for item in content))
    else:
        st.markdown(content)


def build_report(r: dict) -> str:
    sections = [
        ("Summary", r["summary"]),
        ("Action items", r["action_items"]),
        ("Key decisions", r["key_decisions"]),
        ("Open questions", r["questions"]),
    ]
    body = "\n\n".join(f"## {name}\n\n{text}" for name, text in sections)
    return f"# {r['title']}\n\n{body}\n"


# Streamlit reruns the script on every interaction, so keep results in session state
st.session_state.setdefault("result", None)
st.session_state.setdefault("messages", [])

# ---------- Sidebar: input ----------
with st.sidebar:
    st.header("Add a video")
    mode = st.radio("Source", ["Upload file", "YouTube URL"])
    st.caption("YouTube links may not work on this hosted demo. Uploading a file is recommended.")

    url, uploaded = "", None
    if mode == "YouTube URL":
        url = st.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=...")
    else:
        uploaded = st.file_uploader(
            "Audio or video file",
            type=["mp4", "mkv", "mov", "webm", "mp3", "wav", "m4a"],
        )

    analyze = st.button("Analyze video", type="primary", use_container_width=True)

# ---------- Run the pipeline ----------
if analyze:
    source = url.strip()

    if uploaded is None and not source.startswith(("http://", "https://")):
        st.warning("Add a YouTube URL or upload a file first.")
    else:
        temp_path = None
        st.session_state.result = None
        st.session_state.messages = []

        with st.status("Starting", expanded=True) as status:
            try:
                if uploaded is not None:
                    suffix = Path(uploaded.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded.getbuffer())
                        temp_path = source = tmp.name

                st.session_state.result = run_pipeline(source, status)
                status.update(label="Analysis complete", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Analysis failed", state="error")
                st.exception(e)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

# ---------- Results ----------
result = st.session_state.result

if result is None:
    st.title("AI Video Assistant")
    st.write("Add a video in the sidebar to get a summary, action items and a chat about it.")
    st.stop()

st.title(result["title"])

summary_tab, actions_tab, decisions_tab, questions_tab, transcript_tab = st.tabs(
    ["Summary", "Action items", "Key decisions", "Open questions", "Transcript"]
)
with summary_tab:
    show(result["summary"])
with actions_tab:
    show(result["action_items"])
with decisions_tab:
    show(result["key_decisions"])
with questions_tab:
    show(result["questions"])
with transcript_tab:
    st.text_area("Full transcript", result["transcript"], height=350)

st.download_button("Download report", build_report(result), file_name="meeting_report.md")

# ---------- Chat ----------
st.divider()
st.subheader("Chat with your meeting")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask about this video"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking"):
                answer = ask_question(result["rag_chain"], question)
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.error(f"Couldn't get an answer: {e}")