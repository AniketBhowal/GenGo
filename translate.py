from transformers import MarianMTModel, MarianTokenizer
# Load the tokenizer and model for Japanese to English translation
model_name = 'Helsinki-NLP/opus-mt-ja-en'
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)
# Japanese text to translate
japanese_text = "今日はいい天気ですね。"
# Tokenize the input text and prepare it for the model
inputs = tokenizer(japanese_text, return_tensors="pt", padding=True)
# Generate translation using the model
translated_tokens = model.generate(**inputs, max_length=50)
# Decode the generated tokens to get the English translation
english_translation = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
print("Japanese:", japanese_text)
print("English translation:", english_translation)
