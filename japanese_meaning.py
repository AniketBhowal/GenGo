import sys
import json
import asyncio
import requests
from bs4 import BeautifulSoup
from pyppeteer import launch
import nest_asyncio

nest_asyncio.apply()

# -----------------------------
# Jisho API
# -----------------------------
def get_jisho_data(word: str):
    url = f"https://jisho.org/api/v1/search/words?keyword={word}"
    resp = requests.get(url).json()
    if not resp.get("data"):
        return None
    return resp["data"][0]  # top match


# -----------------------------
# Kanji API
# -----------------------------
def get_kanji_info(kanji: str):
    url = f"https://kanjiapi.dev/v1/kanji/{kanji}"
    resp = requests.get(url)
    if resp.status_code == 200:
        return resp.json()
    return None


# -----------------------------
# Tatoeba Scraper
# -----------------------------
async def fetch_tatoeba_html(word: str) -> str:
    browser = await launch(
        headless=True,
        executablePath="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",  # 👈 update if needed
        args=["--no-sandbox"]
    )
    page = await browser.newPage()
    url = f"https://tatoeba.org/en/sentences/search?query={word}"
    await page.goto(url, {"waitUntil": "networkidle2"})
    await asyncio.sleep(2)  # let JS render
    html = await page.content()
    await browser.close()
    return html


def parse_tatoeba_html(html: str):
    soup = BeautifulSoup(html, "lxml")
    sentences = soup.select("div.sentence .text")  # ✅ updated selector
    return [s.get_text(strip=True) for s in sentences]


def get_examples(word: str):
    html = asyncio.get_event_loop().run_until_complete(fetch_tatoeba_html(word))
    sentences = parse_tatoeba_html(html)

    # ✅ Remove duplicates while preserving order
    unique_sentences = list(dict.fromkeys(sentences))

    # ✅ Limit to 3
    return unique_sentences[:4]


# -----------------------------
# Lookup Function
# -----------------------------
def lookup_word(word: str):
    entry = get_jisho_data(word)
    if not entry:
        return {"error": "Word not found on Jisho"}

    japanese = entry["japanese"][0]
    word_text = japanese.get("word", "")
    reading = japanese.get("reading", "")
    senses = ["; ".join(sense["english_definitions"]) for sense in entry["senses"]]

    # Dictionary form (kanji if available, else kana)
    dict_form = word_text or reading
    examples = get_examples(dict_form)

    # Kanji breakdown
    kanji_details = {}
    for char in word_text:
        if "\u4e00" <= char <= "\u9fff":
            info = get_kanji_info(char)
            if info:
                kanji_details[char] = {
                    "kun_readings": info.get("kun_readings", []),
                    "on_readings": info.get("on_readings", []),
                    "meaning": info.get("meanings", []),
                }

    return {
        "word": word_text,
        "reading": reading,
        "meanings": senses,
        "examples": examples,
        "kanji_info": kanji_details,
    }


# -----------------------------
# Main CLI Entry
# -----------------------------
if __name__ == "__main__":
    import traceback
    if len(sys.argv) > 1:
        word = sys.argv[1]
    else:
        print(json.dumps({"error": "No word provided."}, ensure_ascii=False))
        sys.exit(1)
    try:
        info = lookup_word(word)
        output = json.dumps(info, ensure_ascii=False, indent=2)
        sys.stdout.buffer.write(output.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")
    except Exception as e:
        error_output = json.dumps({
            "error": "Exception occurred",
            "message": str(e),
            "trace": traceback.format_exc()
        }, ensure_ascii=False)
        sys.stdout.buffer.write(error_output.encode("utf-8"))
        sys.stdout.buffer.write(b"\n")
