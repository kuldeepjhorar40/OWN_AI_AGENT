import os
import sys
import asyncio
from pathlib import Path
import threading
from threading import Thread
from fastmcp import Client 
from fastmcp.client.transports import StdioTransport
import json
from Utilities.utilities import log


SERVER_FILE_PATH = Path("mcp_server/utilitiesServer.py")
TOOLS = []
NAMES = set()



_client  = None
_loop  = None
_loop_thread = None



def _run(func_name):
    global _loop

    return  asyncio.run_coroutine_threadsafe(func_name , _loop ).result()



async def mcp_connect() :
    transport = StdioTransport(

        command = sys.executable , args = [str(SERVER_FILE_PATH)] , keep_alive = False

    )

    client = Client(transport)

    await client.__aenter__()

    return client


def obj_to_openai_tool(tool):

    return  {
        "type" : "function" , 
        "function" : {
            "name" : tool.name , 
            "description" : tool.description,
            "parameters" : tool.input_schema
        }
    }


def start():
    global _client , _loop ,_loop_thread

    _loop = asyncio.new_event_loop()

    _loop_thread = threading.Thread(target = _loop.run_forever, daemon = True )

    _loop_thread.start()

    _client  = _run(mcp_connect() )

    TOOLS.clear()

    NAMES.clear()

    for tool in _run(_client.list_tools() ) :
        TOOLS.append(obj_to_openai_tool(tool))
        NAMES.add(tool.name)

    # start the mcp client connection with mcp server


def result_to_text(result):
    parts_of_result = []
    for item in result.content:
        if item.type == "text":
            parts_of_result.append(item.text)

    return "\n".join(parts_of_result).strip()



def run_tool(tool_call):
    func_name =  tool_call.function.name

    try:
                
        arguments = json.loads(
            tool_call.function.arguments or "{}"
        )

        #2nd debug log
        log(f"TOOL(🔧):  {func_name}({arguments}) [via MCP]")

        result = _run(_client.call_tool(func_name , arguments))
        result = result_to_text(result)

    except Exception as e :
        result =  f"Error occured while {func_name} tool calling and error  : {e} [via MCP]"

    ##3rd debug log
    log(f"  ↪️   {result}")
    return str(result)
    

def stop():
    global _client, _loop, _loop_thread

    if _client is not None:
        try:
            _run(_client.__aexit__(None, None, None))

        except Exception as e:
            log(f"Could not close MCP connection: {e}")

        _client = None

    if _loop is not None:

        _loop.call_soon_threadsafe(_loop.stop)

        if _loop_thread is not None:
            _loop_thread.join()

        _loop.close()

        _loop = None
        _loop_thread = None

    log("MCP connection stopped.")
