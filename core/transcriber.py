import io

from groq import Groq
from pydub import AudioSegment

MODEL = "whisper-large-v3-turbo"
def transcribe_chunk(client: Groq, path: str) -> str:
   
    audio = AudioSegment.from_file(path).set_channels(1).set_frame_rate(16000)
    buffer = io.BytesIO()
    audio.export(buffer, format="mp3", bitrate="64k")

    response = client.audio.transcriptions.create(
        file=("chunk.mp3", buffer.getvalue()),
        model=MODEL,
    )
    return response.text.strip()


def transcribe_all(chunks: list) -> str:
    client = Groq(max_retries=5)  
    parts = []
    for i, path in enumerate(chunks, start=1):
        print(f"Transcribing chunk {i}/{len(chunks)}")
        parts.append(transcribe_chunk(client, path))
    return " ".join(parts)