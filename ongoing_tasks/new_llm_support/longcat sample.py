import json
import os
from datetime import date

import requests

URL = "https://api.longcat.chat/openai/v1/chat/completions"
API_KEY = os.environ.get("LONGCAT_API_KEY")

if not API_KEY:
    raise SystemExit(
        "Missing LONGCAT_API_KEY. Set it in PowerShell: "
        "$env:LONGCAT_API_KEY=\"your_key\""
    )

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

MODELS_FILE = os.path.join(os.path.dirname(__file__), "模型表.txt")


def load_models(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def post_chat(payload):
    response = requests.post(URL, headers=HEADERS, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def run_tool_call_test(model):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_date",
                "description": "Return current date in YYYY-MM-DD.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    ]
    messages = [
        {
            "role": "user",
            "content": "请调用get_current_date工具并返回日期。",
        }
    ]

    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 1000,
        "temperature": 0.2,
    }

    first = post_chat(payload)
    tool_calls = (
        first.get("choices", [{}])[0]
        .get("message", {})
        .get("tool_calls", [])
    )

    follow_up = None
    if tool_calls:
        tool_call = tool_calls[0]
        tool_id = tool_call.get("id")
        tool_result = date.today().isoformat()

        messages.append(
            {
                "role": "assistant",
                "tool_calls": tool_calls,
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_id,
                "name": "get_current_date",
                "content": tool_result,
            }
        )

        payload["messages"] = messages
        follow_up = post_chat(payload)

    return {"first": first, "follow_up": follow_up}


def run_thinking_test(model):
    messages = [
        {
            "role": "user",
            "content": "请用一句话解释为什么天空是蓝色，不要展示思考过程。",
        }
    ]

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1000,
        "temperature": 0.4,
    }

    if "Thinking" in model:
        payload["reasoning"] = {"effort": "low"}

    return post_chat(payload)


def main():
    models = load_models(MODELS_FILE)

    for model in models:
        print("=" * 80)
        print(f"MODEL: {model}")

        print("-- Tool-call test --")
        tool_result = run_tool_call_test(model)
        print(json.dumps(tool_result, ensure_ascii=False, indent=2))

        print("-- Thinking test --")
        thinking_result = run_thinking_test(model)
        print(json.dumps(thinking_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
