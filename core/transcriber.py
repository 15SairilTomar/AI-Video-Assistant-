import os
import whisper

WHSIPER_MODEL = os.getenv("WHISPER_MODEL", "base")
_model = None
def load_model():
    global _model
    if _model is None:
        print(f"Loading WHISPER Model...")
        _model = whisper.load_model(WHSIPER_MODEL)
        print("Whisper model loaded successfully...")

    return _model

def transcribe_chunk(chunk_path : str) -> str:
    model = load_model()
    result = model.transcribe(chunk_path)
    return result['text']
def transcribe_all(chunks : list) -> str:
    full_transcript = ""
    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i+1}...")
        text = transcribe_chunk(chunk)
        full_transcript += text + " "
    print("Transcription completed")
    return full_transcript
