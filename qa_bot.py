import openai
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import os
# Set your OpenAI API key
from dotenv import load_dotenv
load_dotenv()

# === SET YOUR OPENAI API KEY ===
openai.api_key = os.getenv("OPENAI_API_KEY")
# Load the trained .pkl model
with open("insurance_model.pkl", "rb") as f:
    model_data = pickle.load(f)

texts = model_data["texts"]
embeddings = model_data["embeddings"]

# Ask a question
def ask_question(question):
    # Embed the question
    response = openai.embeddings.create(
        input=[question],
        model="text-embedding-3-small"
    )
    query_embedding = response.data[0].embedding

    # Find the most similar chunk
    similarities = cosine_similarity([query_embedding], embeddings)[0]
    best_idx = similarities.argmax()
    context = texts[best_idx]

    # Send to GPT-4
    chat_response = openai.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a helpful assistant answering questions using the given insurance policy context only."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )

    return chat_response.choices[0].message.content.strip()

# Run loop to ask questions
if __name__ == "__main__":
    print("💬 Ask any question about the insurance policy (type 'exit' to quit):")
    while True:
        q = input("\n🟢 Question: ")
        if q.lower() in ['exit', 'quit']:
            print("👋 Exiting.")
            break
        answer = ask_question(q)
        print("🟣 Answer:", answer)
