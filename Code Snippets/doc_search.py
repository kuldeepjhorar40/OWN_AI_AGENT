
"""
Semantic Search using OpenAI Embeddings.
Knowledge Base se relevant documents retrieve karta hai
using Cosine Similarity.
"""

import os 
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

# Environment variables load karna.
load_dotenv()

# OpenAI client initialize karna.
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

# Model aur Knowledge Base configuration.
EMBED_MODEL = os.getenv("MODEL_EMBEDDING")
KB_FOLDER = os.getenv("KB_FOLDER")


def cosine_similarity(A , B) :
    """Do embedding vectors ke beech similarity calculate karta hai."""

    dotProduct = np.dot(A , B)
    lenA = np.linalg.norm(A)
    lenB = np.linalg.norm(B)

    # Zero division avoid karna.
    if lenA == 0 or lenB  == 0:
        return  0.0

    return dotProduct/(lenA*lenB)


def load_douments(folder=KB_FOLDER):
    """Knowledge Base se saari .txt files load karta hai."""

    documents = []

    for filename in sorted(os.listdir(folder)):

        # Sirf text files process karna.
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder,filename)

        with open(path , "r" , encoding="utf-8") as f:
            documents.append({
                "source" : filename ,
                "text" : f.read(),
            })

    return documents


def get_embedding(text):
    """Input text ka numerical embedding generate karta hai."""

    response = client.embeddings.create(
        model  =  EMBED_MODEL,
        input  = text
    )

    return response.data[0].embedding


def add_embeddings(documents):
    """Har document ka embedding generate karke vector store karta hai."""

    for doc in documents:
        vector = get_embedding(doc['text'])
        doc['vector'] = vector

    return documents


def serach(query , documents , top_k) : 
    """Query ke liye Top-K most relevant documents retrieve karta hai."""

    # User query ka embedding generate karna.
    query_vector = get_embedding(query)

    result = []

    for doc in documents:
        result.append({
            "score" :float(cosine_similarity(query_vector,doc['vector'])),
            "source" : doc["source"],
            "text" : doc["text"],
            "size" : len(doc["text"]),
        })

    # Similarity score ke descending order mein sorting.
    result_sorted  = sorted(
        result ,
        key  = lambda rec : rec['score'] ,reverse = True
        )

    # Highest scoring Top-K documents return karna.
    return result_sorted[:top_k]


def test(user_query , documents , top_k = 3):
    """Search results ka score aur source terminal par display karta hai."""

    print(f" Query : {user_query}")

    results = serach(user_query, documents , top_k)

    for r in results :
        print(
            "score:", f"{r['score']:.2f}",
            ",,, source:", r["source"],
            ",,, size:", r["size"]
        )


# Documents load karke total count display karna.
documents = load_douments(KB_FOLDER)

print(f"Length of Doccuments is {len(documents)}")

# Documents ke embeddings generate karna.
documents = add_embeddings(documents)

# Semantic search execute karna.
user_query = "how many day i will get for maternity leave?"

test(user_query , documents , 3)
