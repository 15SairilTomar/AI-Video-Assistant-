import yt_dlp
from pydub import AudioSegment
import os
import tempfile
from contextlib import contextmanager


def download_youtube_audio(url: str, temp_dir: str) -> str:
    output_path = os.path.join(temp_dir, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192"
            }
        ],
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        filename = os.path.splitext(filename)[0] + ".wav"

    return filename


def convert_to_wav(input_path: str, temp_dir: str) -> str:
    filename = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(temp_dir, filename + "_converted.wav")

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, temp_dir: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start: start + chunk_ms]
        chunk_path = os.path.join(temp_dir, f"chunk{i}.wav")
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


@contextmanager
def process_input(source: str):
    with tempfile.TemporaryDirectory(prefix="videoassistant_") as temp_dir:

        if source.startswith("http://") or source.startswith("https://"):
            print("Detected YouTube URL. Downloading audio...")
            wav_path = download_youtube_audio(source, temp_dir)
        else:
            print("Detected local file. Converting to WAV...")
            wav_path = convert_to_wav(source, temp_dir)

        print("Chunking audio...")
        chunks = chunk_audio(wav_path, temp_dir)

        print(f"Audio ready -- {len(chunks)} chunk(s) created.")

        yield chunks