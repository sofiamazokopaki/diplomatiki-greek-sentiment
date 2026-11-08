from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

frasis = {
    "Ελληνικά":  "Καλημέρα, το κινητό μου χάλασε πάλι!",
    "Greeklish": "Kalimera, to kinito mou xalase pali!",
    "Αγγλικά":   "Good morning, my phone broke again!",
    "Ειρωνεία":  "Τέλεια, πάλι χάλασε το κινητό 🙄",
}

for model in ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]:
    print(model)
    for onoma, keimeno in frasis.items():
        n = client.models.count_tokens(model=model, contents=keimeno).total_tokens
        print(f"   {onoma}: {n} tokens")