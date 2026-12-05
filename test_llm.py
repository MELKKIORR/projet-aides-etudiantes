import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("LLM_API_KEY"))

# 1. Afficher les modèles disponibles sur ton compte
print("Modèles disponibles :")
for m in client.models.list().data:
    print(" -", m.id)

# 2. Tester un appel
modele = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
reponse = client.chat.completions.create(
    model=modele,
    messages=[{"role": "user", "content": "Dis bonjour en une phrase, en français."}],
)
print("\nModèle utilisé :", modele)
print("Réponse :", reponse.choices[0].message.content)
print("Tokens :", reponse.usage.total_tokens)