import asyncio
from pyppeteer import launch
from bs4 import BeautifulSoup
import nest_asyncio

# Fix for running asyncio in VS Code / notebooks
nest_asyncio.apply()

async def fetch_tatoeba_html(word: str) -> str:
    """
    Fetch the fully rendered HTML from Tatoeba for a given Japanese word.
    """
    browser = await launch(
        headless=True,
        executablePath="C:\Program Files\Google\Chrome\Application\chrome.exe",  # <-- Update if your path differs
        args=["--no-sandbox"]
    )
    page = await browser.newPage()
    url = f"https://tatoeba.org/en/sentences/search?query={word}"
    await page.goto(url, {"waitUntil": "networkidle2"})
    # Optional: wait a bit to ensure JS content loads
    await asyncio.sleep(2)
    html = await page.content()
    await browser.close()
    return html

def parse_tatoeba_html(html: str):
    """
    Parse Tatoeba HTML to extract sentences with kanji and furigana.
    Returns a list of dicts: {"full_text": ..., "kanji": ..., "furigana": ...}
    """
    soup = BeautifulSoup(html, "lxml")
    results = []

    # Look for sentences rendered with ng-bind-html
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
    Fetch and parse Tatoeba examples for a given word.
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
