import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS
from types import SimpleNamespace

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
            "content": "Tell me about Python and weather of pune."
        }
        ]  ,
        stream  = True, 
        tools = TOOLS
)

full_response = ""

tool_call =""

calls = {} #index -> tool call being built

for chunk in stream :
    if not chunk.choices[0]:
        continue

    delta = chunk.choices[0].delta
    if delta.tool_calls :
        for tool_call in delta.tool_calls:
            print(tool_call)
            obj = calls.setdefault(
                tool_call.index,
                SimpleNamespace(
                    index = None,
                    function = SimpleNamespace(name = "" , arguments = "") 
                )
            )
            if tool_call.index:
                obj.index = tool_call.index
                if tool_call.function and tool_call.function.name:
                    obj.function.name += tool_call.function.name
                if tool_call.function and tool_call.function.arguments:
                    obj.function.arguments += tool_call.function.arguments



call_list = [] 
for key in sorted(calls):
    call_list.append(key)
        
    