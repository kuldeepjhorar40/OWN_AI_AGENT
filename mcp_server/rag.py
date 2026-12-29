
# ==========================================
# IMPORT REQUIRED LIBRARIES
# ==========================================

import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import json
import logging

logger = logging.getLogger(__name__)


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

# Load variables from the .env file
load_dotenv()

# Initialize OpenAI client using Ollama's API
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


# ==========================================
# CONFIGURATION
# ==========================================

# Embedding model used to convert text into vectors
EMBED_MODEL = os.getenv("MODEL_EMBEDDING")

# Folder containing knowledge base text files
KB_FOLDER = os.getenv("KB_FOLDER")

# File used to store document chunks and embeddings
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")


# ==========================================
# COSINE SIMILARITY
# ==========================================

# Calculate similarity between two vectors
# Returns a value between -1 and 1
def cosine_similarity(A, B):

    # Calculate dot product of both vectors
    dotProduct = np.dot(A, B)

    # Calculate magnitude (length) of both vectors
    lenA = np.linalg.norm(A)
    lenB = np.linalg.norm(B)

    # Avoid division by zero
    if lenA == 0 or lenB == 0:
        return 0.0

    # Return cosine similarity score
    return dotProduct / (lenA * lenB)


# ==========================================
# LOAD DOCUMENTS
# ==========================================

# Read all .txt files from the knowledge base folder
def load_douments(folder=KB_FOLDER):

    documents = []

    # Read filenames in sorted order
    for filename in sorted(os.listdir(folder)):

        # Process only text files
        if not filename.endswith(".txt"):
            continue

        # Create complete file path
        path = os.path.join(folder, filename)

        # Open and read the document
        with open(path, "r", encoding="utf-8") as f:

            documents.append({
                "source": filename,
                "text": f.read(),
            })

    return documents


# ==========================================
# DOCUMENT CHUNKING
# ==========================================

# Split a document into smaller chunks
def document_to_chunk(document):

    chunks_of_doc = []
    chunk_id = 1

    # Split document wherever two newlines occur
    for part in document["text"].split("\n\n"):

        # Remove unnecessary spaces and newlines
        part = part.strip()

        # Ignore empty chunks
        if part:

            chunks_of_doc.append({
                "source": document["source"],
                "chunk_id": int(chunk_id),
                "text": part
            })

            chunk_id += 1

    return chunks_of_doc


# ==========================================
# CREATE CHUNKS
# ==========================================

# Load all documents and split them into chunks
def create_chunks():

    documents = load_douments(KB_FOLDER)

    chunks = []

    # Convert each document into smaller chunks
    for document in documents:
        chunks.extend(document_to_chunk(document))

    return chunks


# ==========================================
# GENERATE EMBEDDINGS
# ==========================================

# Convert text into a numerical vector using embedding model
def get_embedding(text):

    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )

    # Return embedding vector
    return response.data[0].embedding


# ==========================================
# ADD EMBEDDINGS TO CHUNKS
# ==========================================

# Generate and attach an embedding vector to every chunk
def add_embeddings(chunks):

    for chunk in chunks:

        # Generate embedding for chunk text
        vector = get_embedding(chunk['text'])

        # Store embedding inside the chunk
        chunk['vector'] = vector

    return chunks



# ==========================================
# TEST SEARCH FUNCTION
# ==========================================

# Test semantic search with a sample query
def test(user_query, chunks, top_k=3):

    # Retrieve top K relevant chunks
    results = search(user_query, top_k=top_k)

    output_string = ""
    # Display search results
    for r in results:
        output_string += (
            f"score: {r['score']:.2f} - source: {r['source']} - "
            f"size: {r['size']} - text: {r['text']}\n"
        )

    return output_string

# ==========================================
# SAVE VECTOR STORE
# ==========================================

# Save chunks and their embeddings into a JSON file
def save_vector_store(chunks):

    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:

        # indent=4 makes JSON data easier to read(indentation = 4  ,,,, means 4 space )
        json.dump(chunks, f, indent=4)


# ==========================================
# LOAD VECTOR STORE
# ==========================================

# Load previously saved chunks and embeddings from JSON
def load_vector_store():

    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:

        return json.load(f)


def load_chunks():
    # Check whether vector store already exists
    chunks=[]
    if os.path.exists(VECTOR_STORE_FILE):

        # Load existing embeddings instead of generating them again
        chunks = load_vector_store()

        logger.info(
            f"Chunks Emebedding are directly loaded from FILE: "
            f"{VECTOR_STORE_FILE}"
        )

    else:

        # Load documents and create chunks
        chunks = create_chunks()

        # Generate embeddings for all chunks
        chunks = add_embeddings(chunks)

        # Save chunks and embeddings for future use
        save_vector_store(chunks)

        logger.info(
            f"Chunks Emebedding are saved in FILE: "
            f"{VECTOR_STORE_FILE}"
        )
    return chunks



# ==========================================
# MAIN EXECUTION
# ==========================================

chunks = load_chunks()


# Display total number of chunks
# logger.info(f"Length of Doccuments is {len(chunks)}")


# ==========================================
# SEMANTIC SEARCH
# ==========================================

# Find the most relevant chunks for a user query
def search(query,  top_k=3):

    # Convert user query into an embedding vector
    query_vector = get_embedding(query)

    result = []

    # Calculate similarity between query and every chunk
    for chunk in chunks:

        result.append({
            "score": float(
                cosine_similarity(query_vector, chunk['vector'])
            ),
            "source": chunk["source"],
            "text": chunk["text"],
            "size": len(chunk["text"]),
            "chunk_id" :chunk["chunk_id"],
        })

    # Sort results in descending order based on similarity score
    result_sorted = sorted(
        result,
        key=lambda rec: rec['score'],
        reverse=True
    )

    # Return only the top K most relevant chunks
    return result_sorted[:top_k]



