import openai
import pickle
import numpy as np
import os
# Load your OpenAI API key
from dotenv import load_dotenv
load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")  # <-- replace with your actual key

# Load the chunks from your existing script
from utils import extract_text_chunks

chunks = extract_text_chunks("training.pdf")
print(f"{len(chunks)} chunks extracted.")

def get_embeddings(texts, model="text-embedding-3-small"):
    embeddings = []
    for i, text in enumerate(texts):
        print(f"Embedding chunk {i+1}/{len(texts)}")
        response = openai.embeddings.create(
            input=[text],
            model=model
        )
        vector = response.data[0].embedding
        embeddings.append(vector)
    return np.array(embeddings)

# Generate embeddings
embeddings = get_embeddings(chunks)

# Save to .pkl
with open("insurance_model.pkl", "wb") as f:
    pickle.dump({"texts": chunks, "embeddings": embeddings}, f)

print("✅ Model saved to insurance_model.pkl")
