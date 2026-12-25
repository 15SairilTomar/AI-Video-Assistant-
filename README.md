# AI Video Assistant

Turn a meeting or video recording into a summary, action items and a chat you can ask questions.

**Live demo:** https://ai-video-assistant-sairil.streamlit.app/

![App screenshot](screenshot.png)

## Features

- Upload an audio or video file, or paste a YouTube URL (may not work on the hosted demo)
- Speech-to-text transcription
- Auto-generated title and summary
- Action items, key decisions and open questions
- Chat with the transcript using retrieval-augmented generation (RAG)
- Downloadable report

## Tech stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| Transcription | Whisper large v3 turbo (Groq API) |
| LLM | openai/gpt-oss-20b (Groq) |
| Orchestration | LangChain |
| Embeddings | all-MiniLM-L6-v2 |
| Vector store | ChromaDB |
| Audio processing | FFmpeg, pydub, yt-dlp |

## How it works

1. The audio is converted and split into 10-minute chunks.
2. Each chunk is transcribed.
3. The LLM writes the title, summary and extracted points.
4. The transcript is split, embedded and stored in ChromaDB.
5. Chat answers are generated from the most relevant transcript pieces.

## Run locally

Requires Python 3.12 and FFmpeg.

```bash
git clone https://github.com/15SairilTomar/AI-Video-Assistant-.git
cd AI-Video-Assistant-
pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=your-key
```

Then start the app:

```bash
streamlit run app.py
```

## Limitations

- Long recordings may exceed Groq's free-tier limits.
- YouTube may block downloads from cloud servers.