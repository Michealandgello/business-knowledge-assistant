# Basic LLM-powered chat request by itself. Sends a chat completion request to Ollama's local API endpoint and returns response.

# Python library for HTTP requests. Currently using Ollama API for Qwen
import requests 

# Ollama's local API endpoint for chat completion
url = "http://localhost:11434/api/chat"

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant."
    }
]

greeting = ("===================================\n"
            "       QWEN AI CHATBOT       \n"
            "===================================\n"
            "Type 'exit' to quit.\n")

print(greeting)

# Chat code loop
while True:
    user_input = input("You: ")
    # Exit (.lower for case sense)
    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    # Pending because should only add to conversation history if succesful
    pending_messages = messages + [
        {"role": "user", "content": user_input}
    ]

    # Qwen Payload for the chat completion request
    payload = {
        "model": "qwen3.5:4b",
        "messages": pending_messages, # Messages include conversation history for context
        "stream": False # Ollama API streams by default. We want full response, not sent back in chunks
    }

    try:
        # Sends the request to Ollama's API endpoint
        response = requests.post(
            url, 
            json=payload, # jsons are essentially dictionary and lists btw
            timeout=180 # If no response from model in x minutes (or something else), raises exception
        )

        # Raises an error if timeout or other request issues occur
        response.raise_for_status()

        # Extract the AI's response
        result = response.json()
        ai_response = result["message"]["content"]

        # Checks for empty string responses
        if not ai_response.strip(): # .strip removes whitespace to become "if response blank, do this"
            print("Warning: The model returned an empty response.")
            continue

        # Messages variable only changed if successful for unexpected errors
        messages = pending_messages + [
            {"role": "assistant", "content": ai_response}
        ]

        print(f"\nQwen: {ai_response}\n")

    # Raised error
    except requests.exceptions.RequestException as e:
        print(f"\nRequest error: {e}\n")