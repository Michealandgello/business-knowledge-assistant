import requests ## Python library for HTTP requests. Currently using Ollama API for Qwen

# Ollama's local API endpoint for chat completion
url = "http://localhost:11434/api/chat"

# Payload-Qwen parameters (Chat completion request)
payload = {
    "model": "qwen3.5:4b",
    "messages": [
        {"role": "user", 
         "content": "What is an AI agent? Explain it in simple terms."
        }
    ],
    "stream": False # True = sends responses in chunks, False = sends back entire response
}

# Sending the payload to Ollama
response = requests.post(url, json=payload)

# Check if the request was successful (200 = succesful HTTP request)
if response.status_code == 200:
    # Convert response to readable format (JSON)
    result = response.json()
    # Print the AI agent's response
    print(result["message"]["content"])