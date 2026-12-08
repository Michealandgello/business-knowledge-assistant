import math # Cosine similarity calculation
import sys # System exits and for --eval
import requests # For requests.exceptions (HTTP calls in embeddings.py)

from documents import process_documents # To obtain the chunks
# To embed text into vectors and obtain the list of embed chunks
from embeddings import query_prefix, embed_chunks, embed_texts

# Tuple of errors that can come from loading, embedding, or searching
search_errors = (
    FileNotFoundError, # If knowledge/ folder doesn't exist
    requests.exceptions.RequestException, # Any and all request errors
    KeyError, # If a dictionary is missing a key (like "embeddings")
    ValueError, # Manual error like len(batch_embeddings) != len(batch)
)

""" Retrieval test set: (question, answer_file.txt). None is for
questions the knowledge base can't answer. But the model will always
return top_k chunks (top x best results) even if the question is nonesense.
Normal questions may score 0.65-0.85 while nonsensical may have 0.25-0.45. 
Test, then use cutoff point on top_k (like 0.50) so answer will be 
"I don't know" instead of nonsense.""" 
test_cases = [
    ("Can I keep a dog in my apartment?", "pet_policy.txt"),
    ("What do I need to tell management about my animal?", "pet_policy.txt"),
    ("How do I report a leaking pipe?", "maintenance_policy.txt"),
    ("Can I fix the wiring myself?", "maintenance_policy.txt"),
    ("What time does the office open?", "company_overview.txt"),
    ("How can I get in touch with the company?", "company_overview.txt"),
    ("What's the weather like today?", None),
    ("Tell me a joke.", None),
]
"""Calculate Cosine Similarity measures angle between two vectors 
(scores -1 to 1). Basically how close two vectors point to same 
direction regardless of length. Nomic-embed-text turns text into 
a 768-number vector/arrow on a 768-dimensional space. The model was
trained to infer that similar meanings point in similar directions.""" 
def cosine_similarity(vector_a, vector_b):
    # Check because zip() finishes early if lists uneven
    if len(vector_a) != len(vector_b):
        raise ValueError(
            f"Vector sizes differ: {len(vector_a)} vs {len(vector_b)}.")
    
    # Multiply the vector length in a and b then add products up
    # The higher the dot product (positive), the more related 
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    # Finds the length of each arrow to divide them out of product
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    # Safety check to avoid divide by zero (if length is 0)
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product/(magnitude_a*magnitude_b)

# Find the top_k most relevant document chunks
def search_documents(question, embedded_chunks, top_k=3):

    if top_k <= 0: # Can't be zero or it can't return answers
        raise ValueError("top_k must be positive.") # Manually raised error

    # Embed the user's question with "search_query: " for nomic
    query_embedding = embed_texts([query_prefix + question])[0]

    results = []

    # Compare the question against every document chunk
    for chunk in embedded_chunks:
        # Cosine similarity of question and embedding from chunk list
        score = cosine_similarity(query_embedding, chunk["embedding"])

        # Same chunk dictionary but embedding replaced with score
        results.append({
            "id": chunk["id"], # Source & chunk_id 
            "source": chunk["source"], # Filename (and path if subfolder)
            "chunk_id": chunk["chunk_id"], # Chunk position in document
            "text": chunk["text"], # The actual text
            "score": score # How similar question and chunk are in meaning
        })

    """Sort the list by score: highest similarity to lowest, 1 to -1. Close 
    to 1 are similar, to 0 are unrelated, and -1 are opposite (though in 
    models like nomic you will almost never see -1). Key needs function 
    to sort, using lambda to make result function. sort just needs a 
    returned value (score) and reverse to sort in descending order"""
    results.sort(key=lambda result: result["score"], reverse=True)
    # Return dictionaries from first index to top_k
    return results[:top_k]

def print_results(results):
    print("\nMost relevant results:")
    
    # From list, assigns top_k results from starting from 1 using enumerate 
    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}") # Enumerate from 1 to be user friendly
        print(f"ID: {result['id']}") # source & chunk_id
        print(f"Similarity: {result['score']:.4f}") # Score up to 4 decimals 
        print(f"Content: {result['text']}")

# How often a test_cases sentence ranked first or appear in top_k results
def evaluate(embedded_chunks, top_k=3):
    
    # All start from 0
    in_scope = top1_hits = topk_hits = 0

    # Unpack each tuple in test_cases into two variables (question, expected)
    for question, expected in test_cases:
        # Testing to see if the result top answers are actually accurate
        results = search_documents(question, embedded_chunks, top_k)
        best = results[0] # Top answer for that question
        
        # Rebuilt every question. Stores the sources for the top_k
        # The test_cases actually have the answer key to test results
        sources = [result["source"] for result in results]

        # For the out of scope (OOS) questions with no file/knowledge base
        if expected is None: 
            print (f"[out of scope] {question!r}: top score "
            f"{best['score']:.3f} ({best['source']})")
            continue

        # A tally of how well our search_documents works
        in_scope += 1 # Counts all except None test_cases
        top1_hits += sources[0] == expected # If top score matches answer source
        topk_hits += expected in sources # If answer source is in top_k (top 3)

        # Evaluation: If search top answer has same source as answer key
        status = "OK  " if sources[0] == expected else "MISS"
        print (f"[{status}] {question!r}: got {best['source']} " #!r to add quotes
        f"({best['score']:.3f}), expected {expected}") # Given answer vs actual

    # Final rating with counts
    print(f"\nTop-1: {top1_hits}/{in_scope}   Top-{top_k}: {topk_hits}/{in_scope}")

def main():
    # First load then embed with nomic
    try: # 
        chunks = process_documents()
        embedded_chunks = embed_chunks(chunks) if chunks else []
    except search_errors as error: 
        print(f"Startup failed: {error}")
        sys.exit(1)
    if not embedded_chunks: 
        print("No chunks to search or empty folder")
        sys.exit(1)

    # `python search.py --eval` to use test_cases instead of prompt
    if "--eval" in sys.argv:
        try:
            evaluate(embedded_chunks)
        except search_errors as error:
            print(f"Evaluation failed: {error}")
            sys.exit(1)
        return # Skips everything below

    print("Business Knowledge Search")
    print("=========================")

    try:
        while True:
            # Text, input, and stripping the question you type at the same time
            question = input("\nAsk a question (or type 'exit'): ").strip()
            if question.lower() == "exit":
                break
            if not question: # If there was no question
                continue
            try:
                results = search_documents(question, embedded_chunks)
            except search_errors as error:
                print(f"\nSearch failed: {error}")
                continue

            print_results(results)

    except (KeyboardInterrupt, EOFError): # Manual exit signals used in input
        pass # Do nothing


if __name__ == "__main__":
    main()