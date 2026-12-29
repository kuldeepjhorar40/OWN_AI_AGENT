from fastmcp import Client
from pathlib import Path
import asyncio

# SERVER_FILE_PATH1= Path("mcp_server/utilitiesServer.py")
SERVER_FILE_PATH2 = Path("mcp_server/KnowledgebaseServer.py")


SAMPLE_INPUTS = {
    "search_knowledge_base": {
        "query": "What are the benefits of leave?"
    }
}


def result_to_text(result):
    parts_of_result = []
    for item in result.content:
        if item.type == "text":
            parts_of_result.append(item.text)

    return "\n".join(parts_of_result).strip()


async def main():
    async with Client(SERVER_FILE_PATH2) as client:
        tools = await client.list_tools()

        print(f"{SERVER_FILE_PATH2.name} has total {len(tools)} tools")

        for tool in tools:
            print(f"tool.name         :{tool.name}\n")
            print(f"tool.description  : {tool.description}\n")
            print(f"tool.input_schema : {tool.input_schema}\n")

            # tool calling
            result = await client.call_tool(tool.name , SAMPLE_INPUTS.get(tool.name) or {})
            # 1.
            #  print("Result : " , result.content[0].text)
            # 2. 
            print("Result            : " ,result_to_text(result),"\n\n\n")
             

asyncio.run(main())
