
# Standard library imports
import os
import json
from types import SimpleNamespace

# Third-party library imports
from openai import OpenAI
from dotenv import load_dotenv

# Custom imports
from tools import TOOLS, FUNCTION_NAME_TO_FUNCTION, run_tool
from Utilities.utilities import log


# Load environment variables from .env file
load_dotenv()


# Initialize OpenAI client
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)


# Conversation history
messages = []

messages.append(
    {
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
)


# Maximum number of tool-calling steps to avoid indefinite tool calling
MAX_SAFE_STEP_LIMIT = 5


def stream_chat(history):
    """Send conversation history to the model and collect its streamed response and tool calls."""

    stream = client.chat.completions.create(
        model="qwen3:4b",
        messages=history,
        tools=TOOLS,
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


# Main conversation loop
while True:

    user_input = input("\n👨 YOU: ")

    # Exit the conversation
    if user_input.lower() in ["bye", "exit", "stop", "goodbye"]:
        print("ASSISTANT: Goodbye!")
        break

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
            "content": full_response or None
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
        continue
