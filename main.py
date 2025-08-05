from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import List
import openai
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn
import os
from dotenv import load_dotenv
load_dotenv()

# === SET YOUR OPENAI API KEY ===
openai.api_key = os.getenv("OPENAI_API_KEY")  # <-- replace with your actual key
  # <-- Replace with your actual key

# === Load your pre-trained model ===
with open("insurance_model.pkl", "rb") as f:
    model_data = pickle.load(f)

texts = model_data["texts"]
embeddings = model_data["embeddings"]

# === FastAPI Setup ===
app = FastAPI()

# === Request & Response Models ===
class RunRequest(BaseModel):
    documents: str
    questions: List[str]

class RunResponse(BaseModel):
    answers: List[str]

# === Core Logic ===
def ask_question(question: str) -> str:
    # Get embedding for the question
    response = openai.embeddings.create(
        input=[question],
        model="text-embedding-3-small"
    )
    query_embedding = response.data[0].embedding

    # Find the best matching chunk
    similarities = cosine_similarity([query_embedding], embeddings)[0]
    best_idx = similarities.argmax()
    context = texts[best_idx]

    # Ask GPT-4
    completion = openai.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": "You are a helpful assistant answering questions using the provided insurance policy context only."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )

    return completion.choices[0].message.content.strip()

# === API Endpoint ===
@app.post("/hackrx/run", response_model=RunResponse)
async def run_model(request: RunRequest):
    try:
        answers = [ask_question(q) for q in request.questions]
        return {"answers": answers}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# === Run the server (optional for direct run) ===
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
