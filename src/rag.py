import numpy as np
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))


def retrieve(query, index, chunks, k=3, threshold=1.2):
    """
    Retrieve top-k relevant chunks using Gemini embeddings + FAISS.
    Applies similarity threshold to prevent irrelevant retrieval.
    """

    # Guard against empty queries
    if not query.strip():
        return []

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[query]
    )

    query_vector = np.array(
        [response.embeddings[0].values],
        dtype="float32"
    )

    distances, indices = index.search(query_vector, k)

    # If best match is too distant → treat as no relevant retrieval
    if distances[0][0] > threshold:
        return []

    retrieved_chunks = [chunks[i] for i in indices[0]]
    return retrieved_chunks


def generate_answer(query, retrieved_chunks):
    """
    Generate grounded response using Gemini 2.5 Flash.
    Enforces strict hallucination control.
    """

    if not retrieved_chunks:
        return "No relevant policy information found in the knowledge base."

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a policy-aware customer support assistant.

Your task is to answer the user's question using ONLY the provided policy context.

GROUNDING RULES:
- Use ONLY information explicitly present in the context.
- Do NOT infer, assume, or add external knowledge.
- If the answer is fully unavailable, respond EXACTLY with:
  "This information is not available in the provided policy documents."
- If partially available, clearly separate:
  (a) What is stated in the policy
  (b) What is not specified.

RESPONSE FORMAT:

Answer:
Provide a clear and concise response.

Supporting Evidence:
Quote the exact sentence(s) from the context that support your answer.

Context:
{context}

Question:
{query}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text
