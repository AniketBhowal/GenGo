from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import subprocess
from faster_whisper import WhisperModel
import json
import sys
import os
import uuid
import shutil
import logging
import re
# Import transformers for translation
from transformers import MarianMTModel, MarianTokenizer
import asyncio
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
import nest_asyncio

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load Whisper model
whisper_model = WhisperModel("small", device="cpu")  

# Load MarianMT model and tokenizer for Japanese to English translation
translation_model_name = 'Helsinki-NLP/opus-mt-ja-en'
translation_tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
translation_model = MarianMTModel.from_pretrained(translation_model_name)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)  # creates folder if missing

latest_wav_path = None  # keep track of the last converted audio
subtitles = []
translations = []  # store translations corresponding to subtitles


def convert_to_wav(input_path: str) -> str:
    """Convert input file (mp3/mp4/etc.) to wav using ffmpeg"""
    output_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.wav")
    cmd = ["ffmpeg", "-i", input_path, "-ar", "16000", "-ac", "1", output_path, "-y"]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return output_path


def transcribe_audio(audio_path):
    segments, info = whisper_model.transcribe(
        audio_path,
        beam_size=5,
        word_timestamps=True   # <— make sure word-level timestamps are returned
    )
    subtitles_local = []

    for segment_idx, segment in enumerate(segments):
        logging.info(f"Processing segment {segment_idx + 1}")
        for word in segment.words:
            # Debug log
            logging.info(f"Word={word.word}, start={word.start}, end={word.end}")

            if word.start is not None and word.end is not None:
                subtitles_local.append({
                    "start": float(word.start),  # ensure seconds
                    "end": float(word.end),
                    "word": word.word
                })

    return subtitles_local



def split_into_sentences(text):
    """
    Split Japanese text into sentences by punctuation marks '。', '？', '！'.
    Keeps the punctuation at the end of each sentence.
    """
    # Regex to split on sentence-ending punctuation, keeping the punctuation
    sentences = re.findall(r'.+?[。！？]|.+?$', text)
    return [s.strip() for s in sentences if s.strip()]

def merge_subtitles_for_translation(subtitles):
    merged_sentences = []
    current_sentence = ""
    start_time = None
    end_time = None

    for sub in subtitles:
        word = sub.get("word") or sub.get("text")
        if not word:
            continue

        if start_time is None:
            start_time = sub["start"]

        # Replace Japanese comma '、' with normal comma ','
        if word == "、":
            word = ","

        current_sentence += word
        end_time = sub["end"]

        # If word is sentence-ending punctuation, finalize current sentence
        if word in ["。", "？", "！"]:
            # Split current_sentence into sentences (usually 1, but just in case)
            sentences = split_into_sentences(current_sentence)
            for sentence in sentences:
                merged_sentences.append({
                    "start": start_time,
                    "end": end_time,
                    "text": sentence,
                    "word": sentence
                })
            current_sentence = ""
            start_time = None
            end_time = None

    # Add any remaining sentence without trailing punctuation
    if current_sentence:
        sentences = split_into_sentences(current_sentence)
        for sentence in sentences:
            merged_sentences.append({
                "start": start_time if start_time is not None else 0,
                "end": end_time if end_time is not None else 0,
                "text": sentence,
                "word": sentence
            })

    return merged_sentences

def translate_subtitles(subtitles_list):
    translations_local = []
    logging.info("Starting translation of subtitles...")
    for idx, subtitle in enumerate(subtitles_list):
        word = subtitle["word"]
        inputs = translation_tokenizer.prepare_seq2seq_batch([word], return_tensors="pt")
        translated = translation_model.generate(**inputs)
        translated_text = translation_tokenizer.decode(translated[0], skip_special_tokens=True)
        translations_local.append(translated_text)
        logging.info(f"Translated sentence {idx + 1}/{len(subtitles_list)}: {word} -> {translated_text}")
    logging.info("Translation complete.")
    return translations_local


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global latest_wav_path, subtitles, translations

    # Save uploaded file
    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(temp_path, "wb") as buffer_file:
        shutil.copyfileobj(file.file, buffer_file)

    # Convert to wav
    latest_wav_path = convert_to_wav(temp_path)

    # Generate raw word-level subtitles (for frontend)
    subtitles = transcribe_audio(latest_wav_path)

    # Merge raw subtitles into sentences split by '。' for translation
    merged_for_translation = merge_subtitles_for_translation(subtitles)

    # Translate merged sentences
    translations = translate_subtitles(merged_for_translation)

    return {"message": "File uploaded and processed", "filename": file.filename}

@app.get("/subtitles")
def get_subtitles():
    global subtitles
    if not subtitles:
        return JSONResponse([])
    return JSONResponse(subtitles)


@app.get("/translations")
def get_translations():
    global translations
    if not translations:
        return JSONResponse([])
    return JSONResponse(translations)


class WordRequest(BaseModel):
    word: str


@app.post("/click_word")
def click_word(req: WordRequest):
    word = req.word
    python_executable = sys.executable  # ensures same Python environment
    result = subprocess.run(
        [python_executable, "japanese_meaning.py", word],
        text=True,
        encoding="utf-8",
        capture_output=True
    )
    print(f"Subprocess stdout:\n{result.stdout}")
    print(f"Subprocess stderr:\n{result.stderr}")
    try:
        output = json.loads(result.stdout)
    except json.JSONDecodeError:
        output = {"error": "Failed to parse output", "raw_output": result.stdout, "stderr": result.stderr}
    return JSONResponse(output)


async def fetch_tatoeba_html(word: str) -> str:
    """
    Fetch the fully rendered HTML from Tatoeba for a given Japanese word using Playwright.
    """
    async with async_playwright() as p:
        # Use Playwright's bundled Chromium (no need to point at local Chrome)
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
        context = await browser.new_context()
        page = await context.new_page()

        url = f"https://tatoeba.org/en/sentences/search?query={word}"
        await page.goto(url, wait_until="networkidle")
        # Small wait to ensure dynamic content has rendered
        await page.wait_for_timeout(1000)

        html = await page.content()
        await context.close()
        await browser.close()
        return html

def parse_tatoeba_html(html: str):
    """
    Parse Tatoeba HTML to extract sentences with kanji and furigana.
    Returns a list of dicts: {"full_text": ..., "kanji": ...}
    """
    soup = BeautifulSoup(html, "lxml")
    results = []

    # Look for sentences rendered with ng-bind-html (same logic as before)
    sentences = soup.find_all("span", attrs={"ng-bind-html": True})
    for s in sentences:
        full_text = s.get_text(strip=True)

        # Optional: get highlighted kanji
        kanji_spans = s.find_all("span", class_="match")
        kanji_text = [k.get_text(strip=True) for k in kanji_spans]

        results.append({
            "full_text": full_text,
            "kanji": kanji_text
        })
    return results

def get_tatoeba_sentences(word: str):
    """
    Fetch and parse Tatoeba examples for a given word (synchronous wrapper).
    """
    html = asyncio.get_event_loop().run_until_complete(fetch_tatoeba_html(word))
    return parse_tatoeba_html(html)

# ------------------------
# Example usage
if __name__ == "__main__":
    word = "公共交通機関"
    examples = get_tatoeba_sentences(word)
    for i, ex in enumerate(examples, start=1):
        print(f"{i}. Full sentence: {ex['full_text']}")
        print(f"   Kanji highlights: {', '.join(ex['kanji']) if ex['kanji'] else 'None'}\n")

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
