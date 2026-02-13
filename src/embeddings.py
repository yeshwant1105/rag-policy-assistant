import numpy as np
import faiss
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

def get_embeddings(texts):
    embeddings = []

    for text in texts:
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=[text]
        )

        vector = np.array(
            response.embeddings[0].values,
            dtype="float32"
        )

        embeddings.append(vector)

    return embeddings


def build_faiss_index(embeddings):
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index
