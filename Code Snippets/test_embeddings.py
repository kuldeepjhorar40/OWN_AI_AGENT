import os 
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

response = client.embeddings.create(
    model = os.getenv("MODEL_EMBEDDING"),
    input = ["i am engineer" , "python is good programming language."  , "he is a coder."]
    
)

print("response : " ,response)
print("\n\n\n response embedding : " ,response.data[0].embedding)
print("\n\n\n response embedding length : " ,len(response.data[0].embedding))
print("\n\n\n")

for i , emb  in enumerate(response.data):
    print(f"Embedding {i} length :  {len(emb.embedding)}")
    print(emb.embedding[:5])
