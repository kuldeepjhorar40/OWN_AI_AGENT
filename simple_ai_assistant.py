
# Standard library imports
import os
import json
from types import SimpleNamespace

# Third-party library imports
from openai import OpenAI
from dotenv import load_dotenv

# Custom imports
from tools import TOOLS as LOCAL_TOOLS, FUNCTION_NAME_TO_FUNCTION, run_tool as Local_run_tool
from Utilities.utilities import log
from memory import load_chat , list_chats , save_chat
import mcp_client 

# Load environment variables from .env file
load_dotenv()


# Initialize OpenAI client
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


System_prompt =     {
        "role": "system",
        "content": (
            "You are a helpful, humble assistant. "

            "Answer general questions (programming, science, advice) "
            "from your own knowledge. "

            "Use get_curr_time for current date and time questions. "
            "Use get_curr_city when the user asks about their current city. "
            "Use get_city_weather for weather-related questions. "

            "Use user_organization_info whenever the user asks about "
            "their company, organization, HR policies, employee benefits, "
            "leave policies, or other organization-specific information. "

            "Never invent company policies. "
            "Use the retrieved knowledge base information to answer. "

            "Keep answers under 100 words."
        )
    }



# Conversation history
messages = [System_prompt]


chat_file_path = None

# Maximum number of tool-calling steps to avoid indefinite tool calling
MAX_SAFE_STEP_LIMIT = 5


mcp_client.start()

TOOLS =  LOCAL_TOOLS + mcp_client.TOOLS


def stream_chat(history):
    """Send conversation history to the model and collect its streamed response and tool calls."""

    stream = client.chat.completions.create(
        model="qwen3:4b",
        messages=history,
        tools= TOOLS,
        stream=True,
    )

    full_response = ""
    call_list = []
    calls = {}
    label_assistant_printed = False
    try :
        for chunk in stream:

            if not chunk.choices:
                continue

            content_peice = chunk.choices[0].delta.content

            # 1. Collect and print the assistant's text response
            if content_peice:

                if not label_assistant_printed:
                    print("🤖 ASSISTANT : ", end="", flush=True)

                    # Print the assistant label only once
                    label_assistant_printed = True

                print(content_peice, end="", flush=True)
                full_response += content_peice

                # end="" prevents print() from adding a new line after every chunk.
                # flush=True prints each received chunk immediately instead of waiting.


            # 2. Collect streamed tool calls
            delta = chunk.choices[0].delta

            if delta.tool_calls:

                for tool_call_chunk in delta.tool_calls:

                    index = tool_call_chunk.index

                    obj = calls.setdefault(
                        index,
                        SimpleNamespace(
                            index=index,  # Store the tool-call index
                            id="",
                            function=SimpleNamespace(
                                name="",
                                arguments=""
                            )
                        )
                    )

                    # Collect the tool-call ID
                    if tool_call_chunk.id:
                        obj.id += tool_call_chunk.id

                    # Collect the function name and arguments
                    if tool_call_chunk.function:

                        if tool_call_chunk.function.name:
                            obj.function.name += tool_call_chunk.function.name

                        if tool_call_chunk.function.arguments:
                            obj.function.arguments += tool_call_chunk.function.arguments

    except KeyboardInterrupt:
        print("\n {Stopped by You or Any keyBoard Interuppt.}")

        
    # Move to the next line after streaming the assistant's response
    if label_assistant_printed:
        print()

    # Arrange tool calls according to their index
    for key in sorted(calls):
        call_list.append(calls[key])

    return full_response, call_list


def build_dict_from_toolCalls(tool_calls):
    """
    Convert the tool_calls list into a list of dictionaries.

    When we call the LLM again using the API, it expects tool_calls
    in dictionary format.

    Example:
    [
        {tool_call_dict1},
        {tool_call_dict2},
        ...
    ]
    """

    tool_calls_list_of_dict = []

    for tool_call in tool_calls:

        obj = {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        }

        tool_calls_list_of_dict.append(obj)

    return tool_calls_list_of_dict


# print saved chat as numbered list
def show_chats(chats):
    for i, chat in enumerate(chats, start=1):
        print(
            f"{i}. {chat['title']} - "
            f"{chat['count']} messages "
            f"(Last Updated: {chat['updated']})"
        )


#1.offer to continue the last saved chat

existing_chats = list_chats()

if existing_chats:
    last_chat = existing_chats[0]

    answer = input(
        f"Continue your last chat {last_chat['title']}? (y/n): "
    ).strip().lower()

    if answer == "y":
        data = load_chat(last_chat["path"])

        if data is not None:
            messages = [System_prompt] + data.get("messages", [])
            chat_file_path = last_chat["path"]

            print(
                f"Resumed: {last_chat['title']} "
                f"({len(data.get('messages'))} messages)..."
            )


def run_tool(tool):
    tool_name = tool.function.name
    if tool_name in mcp_client.NAMES :
        return mcp_client.run_tool(tool)
    else :
        return Local_run_tool(tool)

# Main conversation loop
while True:

    user_input = input("\n👨 YOU: ")

    # Empty input ko ignore karo
    if not user_input:
        continue  

    # Exit the conversation
    if user_input.lower() in ["bye", "exit", "stop", "goodbye"]:
        print("ASSISTANT: Goodbye!")
        break


    # now user can also give commands like /new , /chats  , /resume , /NEW , /CHATS  , /RESUME
    command  = user_input.strip().lower()

    # Unknown slash commands ko reject karo
    if command.startswith("/") and command not in ["/new" , "/chats" , "/resume"]:
        print("Unknown command. Available: /new, /chats, /resume")
        continue
    
    if command =="/new":
        messages = [System_prompt]

        print("Starting a new chat. THe old one is still saved.")

        chat_file_path = None
        continue


    if command =="/chats":
        chats  = list_chats()

        if chats :
            show_chats(chats)

        else : 
            print("No saved chat Yet.")
        continue


    if command =="/resume":
        chats = list_chats()

        if not chats : 
            print("No saved chat Yet.")
            continue

        show_chats(chats)
        choice = input("Chat Numberto resume (Press Enter to cancel): ")

        if not choice:
            continue

        if not choice.isdigit() or not( 1<= int(choice) <= len(chats) ):
            print("Cancelled. Invalid Choice.")
            continue

        picked_chat = chats[int(choice)-1]

        data = load_chat(picked_chat["path"])

        if data  is  None :
            print("That chat could not be loaded.")

            continue

        messages = [System_prompt]  +  data["messages"]
        # we add system prompt first beacuse old system prompt not able to overrirde our new system prompt

        chat_file_path = picked_chat['path']
        
        print(f"Resumed :  {picked_chat["title"]}  ( { len(data['messages'])})... ")

        continue

        


    # Add the user's message to conversation history
    messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )


    # CHAIN TOOL CALLING
    for step in range(0, MAX_SAFE_STEP_LIMIT):

        full_response, tool_calls = stream_chat(messages)

        # Save the complete assistant message, including tool calls if present
        # msg = response.choices[0].message

        assistant_message = {
            "role": "assistant",
            "content": full_response or ""
        }

        if tool_calls:
            assistant_message["tool_calls"] = (
                build_dict_from_toolCalls(tool_calls)
            )

        messages.append(assistant_message)


        # Stop the loop if the model does not request any tool
        if not tool_calls:
            break


        # Debug log: show the current step and number of requested tool calls
        log(f"Step {step + 1}: model requested {len(tool_calls)} tool call")

        # Execute each requested tool
        for tool_call in tool_calls:

            result = run_tool(tool_call)

            # Add the tool result to conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                }
            )


    else:
        # This block executes when the for loop completes without a break
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "Model have reached max tool calling limit "
                    "and hit the max limit of for loop"
                )
            }
        )

        print("🤖 Assistant : Model have reached max tool calling limit")
        chat_file_path = save_chat(chat_file_path ,messages[1:])
        continue



    chat_file_path = save_chat(chat_file_path ,messages[1:])