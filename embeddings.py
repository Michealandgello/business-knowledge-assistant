import sys # For exits
import requests # Using Ollama API so need requests to communicate
from documents import process_documents # Using the function for chunking
# Embedding mathematical meaning into chunks using nomic-embed-text

# Nomic was trained with question("search_query") and answer("search_document") pairs
document_prefix = "search_document: " # Stored text gets ("search_document: ")
query_prefix = "search_query: " # User questions start with ("search_query: ")

# Embed_url to access nomic embed model through Ollama API
embed_url = "http://localhost:11434/api/embed"
# Embeding models convert text into floating point list (vectors)
embed_model = "nomic-embed-text" # A list of vectors that represent its meaning 
timeout_seconds = 180

# Chunks per request. Middle ground: Too small= many requests Too big= Overwhelm model
batch_requests = 32

# Send chunks to Ollama and return one embedding per text 
def embed_texts(texts, batch_size=batch_requests):
    
    embeddings = []

    # From 0 to the end of the text. Index iterates by batch_size
    for i in range(0, len(texts), batch_size):

        # Selects chunks from list: From index to batch_size + index
        batch = texts[i:i + batch_size]

        response = requests.post(
            embed_url,
            json={"model": embed_model, "input": batch}, # Payload
            timeout=timeout_seconds
        )
        response.raise_for_status() # Check HTTP status code Ollama sends back

        # Converts then looks up embeddings in dictionary to pull vector list
        # List of 768 floats (nomic length is 768) for each string/chunk sent
        batch_embeddings = response.json()["embeddings"] 

        # Do embed numbers match batch numbers? Zip silently drops if lists uneven
        if len(batch_embeddings) != len(batch):
            raise ValueError( # Won't return embeddings if mismatched
                f"Sent {len(batch)} texts but received {len(batch_embeddings)} embeddings."
            )
        # Append treats each vector pass as a single object: [[vec0,vec1],[vec2,vec3]]
        embeddings.extend(batch_embeddings) # Extend makes it a flat list, not nested

    return embeddings

# Adds the embeddings as a new key in each respective chunk's dictionary
def embed_chunks(chunks):

    # Task prefix is added only to what is sent to the model (never in chunk["text"])
    texts = [document_prefix + chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)
    
    # Loops for each element in the chunks and embeddings list to return a new list
    return [ # Brackets are list that adds dictionaries from each run inside curly braces
        {**chunk, "embedding": embedding} # Curly add all chunk elements, plus embedding
        for chunk, embedding in zip(chunks, embeddings)
    ]

def main():
    # Load documents then chunk them
    try:
        chunks = process_documents()
    except FileNotFoundError as error:
        print(error)
        sys.exit(1)

    if not chunks:
        print("No chunks to embed or empty folder") # Knowledge folder could be empty
        sys.exit(1)
    
    # Extract then embed text. Attach each vector to its chunk
    try:
        embedded_chunks = embed_chunks(chunks)

    # For failed requests, missing keys in response.json, and manually raised error    
    except (requests.exceptions.RequestException, KeyError, ValueError) as error:
        print(f"Embedding failed: {error}")
        sys.exit(1)

    print(f"\nSuccessfully embedded {len(embedded_chunks)} chunks!")

    first = embedded_chunks[0] # Just one for now
    print(f"ID: {first['id']}")
    print(f"Source: {first['source']}")
    print(f"Chunk ID: {first['chunk_id']}")
    print(f"Vector dimensions: {len(first['embedding'])}")


if __name__ == "__main__":
    main()