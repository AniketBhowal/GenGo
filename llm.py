from langchain.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="schroneko/gemma-2-2b-jpn-it")

prompt_template_kanji = PromptTemplate(
    input_variables=['word'],
    template=(
        "Explain the Japanese word '{word}'. "
        "Break down the kanji or kanjis used, give the readings for all the kanjis (onyomi & kunyomi), "
        "No need to mention the definition of kunyomi or onyomi "
        "no need for romaji readings. "
        "The example format for a word with 2 kanjis should be like this: "
        "Word: <word>\n"
        "Kanji: <kanji1> (Onyomi:<onyomi1>, Kunyomi:<kunyomi1>), <kanji2> (Onyomi:<onyomi2>, Kunyomi:<kunyomi2>)...\n"
        "Meaning: <meaning of entire word>\n"
        "Example sentences: <example sentence 1>, <example sentence 2>\n"
        "If the word has only one kanji, just follow the same format but with only one kanji."
        
    )
)

p = prompt_template_kanji.format(word="花火")  
print(p)

response = llm.invoke(p)
print(response)
