import os 
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

def get_embedding(text) : 
    response = client.embeddings.create(
        model = os.getenv("MODEL_EMBEDDING"),
        input = text,
    )
    return response.data[0].embedding


def cosine_similarity(A , B) :
    dotProduct = np.dot(A , B)
    lenA = np.linalg.norm(A)
    lenB = np.linalg.norm(B)
    return dotProduct/(lenA*lenB)



text1 = "pyhton is programming language."
text2 = "pyhton is used to write AI related code snippets."
text3 = "I love eating Apples every morning."

emb1 = get_embedding(text1)
emb2 = get_embedding(text2)
emb3 = get_embedding(text3)

# print(response)
print("Sematic similarty (( OF TEXT 1 AND 2 )) : " , cosine_similarity( emb1 , emb2 ))
print("Sematic similarty (( OF TEXT 2 AND 3 )) : " , cosine_similarity( emb2 , emb3 ))
print("Sematic similarty (( OF TEXT 1 AND 3 )) : " , cosine_similarity( emb1 , emb3 ))
