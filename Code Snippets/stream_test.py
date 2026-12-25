import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


client  = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
    timeout=180.0
)

print("Generating response...\n")

stream = client.chat.completions.create(
    
        model = os.getenv("MODEL"),
        messages = [
             {
            "role": "system",
            "content": "Answer directly and concisely. Do not show internal reasoning. Keep answers under 100 words."
        },
        {
            "role": "user",
            "content": "Tell me about Python."
        }
        ]  ,
        stream  = True, 
)

full_response = ""
for chunk in stream :
    if not chunk.choices[0]:
        continue
    content_peice  = chunk.choices[0].delta.content
    if content_peice:
        print(content_peice , end = ""  , flush= True) 
        full_response+=content_peice
        # 1. end = ""  reperesent that while data steaming in chunks no new line(print function always end with new line so we use wnd = "")
        #2. flush  = true  means(print is a optimised function it try print all given content_peice at once but flush true print the data chunk immediately as we get them )


print("\n\nFull response : " , full_response)
