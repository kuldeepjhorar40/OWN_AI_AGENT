
import os
import json
from datetime import datetime
from dotenv import load_dotenv

# .env file se environment variables load karo
load_dotenv()

CHAT_FOLDER = os.getenv("CHAT_FOLDER")


def list_chats():
    """Saved chats ki list return karo, latest chat sabse upar."""

    chats = []

    # Check karo ki chat folder exist karta hai ya nahi
    if not CHAT_FOLDER or not os.path.exists(CHAT_FOLDER):
        return chats

    # Folder ke andar saari JSON files check karo
    for filename in os.listdir(CHAT_FOLDER):

        if not filename.endswith(".json"):
            continue

        path = os.path.join(CHAT_FOLDER, filename)

        # JSON file se chat data load karo
        data = load_chat(path)

        if data is None:
            print(f"Unreadable data in this file: {path}")
            continue

        chats.append({
            "path": path,
            "title": data.get("title", "Untitled"),
            "updated": data.get("updated", ""),
            "count": len(data.get("messages", []))
        })

    # Latest updated chat ko first position par rakho
    chats.sort(
        key=lambda chat: chat["updated"],
        reverse=True
    )

    return chats


def load_chat(path):
    """JSON file se saved conversation read karo."""

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except (OSError, json.JSONDecodeError) as e:
        print(f"Error loading chat: {e}")
        return None


def save_chat(path, messages):
    """Conversation ko JSON file mein save/update karo."""

    if not CHAT_FOLDER:
        raise ValueError("CHAT_FOLDER is not configured in .env")

    # Folder exist nahi karta toh create kar do
    os.makedirs(CHAT_FOLDER, exist_ok=True)

    # New chat ke liye unique filename generate karo
    if path is None:
        filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        path = os.path.join(CHAT_FOLDER, f"{filename}.json")

    # Chat ka title, update time aur messages store karo
    data = {
        "title": messages[0]["content"][:40] if messages else "New Chat",
        "updated": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "messages": messages,
    }

    # Temporary file mein write karo, phir original replace karo
    # Isse incomplete write ke case mein original file safe rehti hai
    temp_path = path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    os.replace(temp_path, path)

    return path
