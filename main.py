from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import numpy as np
import openai
import pickle
import os
import logging

# === Setup ===
load_dotenv()
logging.basicConfig(level=logging.INFO)

openai.api_key = os.getenv("OPENAI_API_KEY")

# === Load Precomputed Data ===
with open("model/insurance_model.pkl", "rb") as f:
    model_data = pickle.load(f)

texts: List[str] = model_data["texts"]
embeddings: np.ndarray = np.array(model_data["embeddings"]).astype("float32")

# === FastAPI ===
app = FastAPI()


# === Request & Response Schemas ===
class RunRequest(BaseModel):
    documents: str
    questions: List[str]


class RunResponse(BaseModel):
    answers: List[str]


# === Core QA Logic ===
def ask_question(question: str) -> str:
    try:
        # Step 1: Embed question
        response = openai.embeddings.create(
            input=[question],
            model="text-embedding-3-small"
        )
        query_embedding = np.array(response.data[0].embedding).reshape(1, -1)

        # Step 2: Cosine similarity
        similarity_scores = cosine_similarity(query_embedding, embeddings)[0]
        best_idx = np.argmax(similarity_scores)
        context = texts[best_idx]

        # Step 3: GPT-4 answer
        completion = openai.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use the given insurance policy context only to answer the question accurately."
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}"
                }
            ]
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        logging.error(f"Error processing question: {e}")
        return "I'm sorry, I couldn't process this question."


# === API Endpoint ===
@app.post("/hackrx/run", response_model=RunResponse)
async def run_model(request: RunRequest):
    try:
        answers = [ask_question(q) for q in request.questions]
        return RunResponse(answers=answers)
    except Exception as e:
        logging.error(f"API Error: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")
