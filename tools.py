from datetime import datetime
import requests
from Utilities.utilities import log     
import json
from rag import search


def get_curr_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_curr_city():
    return "delhi"


def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response  = requests.get(url ,timeout = 10)
    response.raise_for_status() #if : response status code code is 200 ok than it will not do anthing ,,,,, else : handle error
    return response.text


def search_knowledge_base(query):
    log(f"📚 Knowledge base search : {query}")
    results = search(query , top_k = 2)
    
    for r in results:
        log(
            f"Score: {r['score']:.2f} - "
            f"Source: {r['source']} #{r['chunk_id']}"
        )

    ### -----1. one way to return output ------
    # output_string = ""
    # # Display search results
    # for r in results:
    #     output_string += f"score: {r['score']:.2f} - source: {r["source"]} - size: {r["size"]} - text: {r["text"]} \n"
    #return output_string

    ### -----2. one way to return output  ------
    blocks = []
    for r  in results :
        sourceFileName = r['source']
        chunk_id = r['chunk_id']
        chunkText = r['text']
        header = f"[{sourceFileName}]  #{chunk_id}"
        block  = f"{header}\n{chunkText}"
        blocks.append(block)

    return "\n\n".join(blocks)


TOOLS = [
    {
        "type" : "function",
        #always function
        "function" : {
            "name" : "get_curr_time",
            "description" : "Get the current date and time" ,
            "parameters" : {
                "type": "object",
                "properties": {},
                "required": []
            } 
        }
    }
    ,
    {
        "type" : "function",
        #always function
        "function" : {
            "name" : "get_curr_city",
            "description" : "Return the current city of user  , user city  " ,
            "parameters" : {
                "type": "object",
                "properties": {},
                "required": []
            } 
        }
    },
    {
            "type" : "function",
            #always function
            "function" : {
                "name" : "get_city_weather",
                "description" : "Return Given City weather details" ,
                "parameters" : {
                    "type": "object",
                    "properties": {
                        "city" : {
                            "type" : "string" ,
                            "description" : "The city to get the weather for"
                        }
                    },
                    "required": ["city"]
                } 
            }
    },
    {
    "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the organization's knowledge base and return relevant information based on the user's query.Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident reports and travel expense policies. Use it for any question about company policies or documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question about the organization.The user's question, rewritten as a short, self-contained search query."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

FUNCTION_NAME_TO_FUNCTION = {
    "get_curr_time"  : get_curr_time,
    "get_curr_city"  : get_curr_city,
    "get_city_weather"  : get_city_weather,
    "search_knowledge_base" : search_knowledge_base,
}

def run_tool(tool_call):
    func_name =  tool_call.function.name

    try:
        function_fn = FUNCTION_NAME_TO_FUNCTION[
                    func_name
        ]
                
        arguments = json.loads(
            tool_call.function.arguments or "{}"
        )

        #2nd debug log
        log(f"TOOL(🔧):  {func_name}({arguments})")

        result = function_fn(**arguments)

    except Exception as e :
        result =  f"Error occured while {func_name} tool calling and error  : {e}"

    ##3rd debug log
    log(f"  ↪️   {result}")
    return str(result)
    