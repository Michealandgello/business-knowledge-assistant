import math # Cosine similarity calculation
import sys # System exits and for --eval
import requests # For requests.exceptions (HTTP calls in embeddings.py)
from collections import defaultdict # So dictionary does not crash for new keys 

from documents import process_documents # To obtain the chunks
# To embed text into vectors and obtain the list of dictionary with embed chunks
from embeddings import query_prefix, embed_chunks, embed_texts
from lease_test_cases import test_cases 
""" The test_cases (now in lease_test_cases.py) include questions the 
knowledge base can't answer. But the model will always return top_k 
chunks (top x best results) even if the question is nonesense.
Normal questions may score 0.65-0.85 while nonsensical may have 0.25-0.45. 
Test, then use cutoff point on top_k (like 0.50) so answer will be 
"I don't know" instead of nonsense. (evaluate prints the real score ranges)""" 

# Tuple of errors that can come from loading, embedding, or searching
search_errors = (
    FileNotFoundError, # If knowledge/ folder doesn't exist
    requests.exceptions.RequestException, # Any and all request errors
    KeyError, # If a dictionary is missing a key (like "embeddings")
    ValueError, # Manual error like len(batch_embeddings) != len(batch)
)

"""Calculate Cosine Similarity measures angle between two vectors 
(scores -1 to 1). Basically how close two vectors point to same 
direction regardless of length. Nomic-embed-text turns text into 
a 768-number vector/arrow on a 768-dimensional space. The model was
trained to infer that similar meanings point in similar directions.""" 
def cosine_similarity(vector_a, vector_b):
    # Check because zip() finishes early if lists uneven
    if len(vector_a) != len(vector_b):
        raise ValueError( # Manually raised and ends function
            f"Vector sizes differ: {len(vector_a)} vs {len(vector_b)}.")
    
    # Multiply pair of matching numbers in a and b then add products up
    # The higher the dot product (positive), the more related 
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    # Finds the length of each arrow to divide them out of product
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    # Safety check to avoid divide by zero (if length is 0)
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product/(magnitude_a*magnitude_b)

# Finds top_k most relevant doc chunks from embedded process_documents list
def search_documents(question, embedded_chunks, top_k=3):

    if top_k <= 0: # Can't be zero or it can't return answers
        raise ValueError("top_k must be positive.") # Manually raised error

    # Embed the user's question with "search_query: " for nomic
    query_embedding = embed_texts([query_prefix + question])[0]

    results = []

    # Compare question against giant list of embedded document chunks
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
    to sort, using lambda to make result function. sort just needs a returned
    value to sort by (score) and reverse=True to sort in descending order"""
    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:top_k] # Return dictionaries from beginning to top_k

def print_results(results): # Print top_k of the results list
    print("\nMost relevant results:")
    # Prints top_k dictionary results starting from index 1 (result list)
    for index, result in enumerate(results, start=1):
        print(f"\nResult {index}") # First index is 1 (user friendly)
        print(f"ID: {result['id']}") # source & chunk_id
        print(f"Similarity: {result['score']:.4f}") # Score with 4 decimals
        print(f"Content: {result['text']}") # The chunk for that index/key

# How often a test_cases sentence ranked first or appear in top_k results
# How the scores of right answers compare to the nonsense questions
def evaluate(embedded_chunks, top_k=3):
    
    # All start from 0
    in_scope = top1_hits = topk_hits = 0

    """by_kind is a dictionary. Runs lambda when finding a new key to give it 
    a two int list (instead of crashing). The key is the kind and the value is 
    the list. by_kind["casual"][1] is the total casual questions and
    by_kind["casual"][0] is the total amount of best guesses/results (top-1 hits)"""
    by_kind = defaultdict(lambda: [0,0]) # Store counts to calculate accuracy (correct/total)
    correct_scores = [] # Best similarity scores when guess is correct
    out_scores = [] # Best similarity scores for out of scope (OOS) question
    
    # Each test is a tuple with four items: question, sources, answerable, kind
    # Loop unpacks each tuple into four variables
    # Answerable isn't used (for testing refusals later)
    for question, sources, answerable, kind in test_cases:
        # Testing to see if the result top guesses are actually accurate
        results = search_documents(question, embedded_chunks, top_k)
        best = results[0] # Store dictionary of top guess for that question

        # For each answer/guess in results, add source and score as a tuple
        # Still ordered. Used to print misses
        ranked = [(result["source"], result["score"]) for result in results]

        # For the OOS questions: empty () tuple is False- no file/knowledgebase
        if not sources: # True when no file in knowledgebase matches: ()
            out_scores.append(best["score"]) # Add score to OOS list
            print(f"[out of scope] {question!r}: top score " # !r adds quotes to-
                  f"{best['score']:.3f} ({best['source']})") # highlight question
            continue # Skip in-scope scoring below since OOS

        # A tally of how well our search_documents works
        in_scope += 1 # Counts all except OOS (sourceless) test_cases
        by_kind[kind][1] += 1 # How many of that kind of question

        # True/False booleans that only add 1 if True
        top1_ok = best["source"] in sources # Is #1 score source in answer key?
        # For all the tuples in top_k, is any source in the answer key?
        # Check if any top_k guess is correct. Score irrelevant, use throwaway _ 
        topk_ok = any(source in sources for source, _ in ranked)

        # Cleaner since boolean statements are now variables that adds to hits
        top1_hits += top1_ok # Total # of correct top search results (guesses) 
        topk_hits += topk_ok # If at least one top_k guess has the correct source
        by_kind[kind][0] += top1_ok # Total num of correct top guesses for this kind

        # Evaluation: OK– Correct file. MISS– show expected file and whole top_k
        # top_k with scores to see if it was a near tie or not        
        if top1_ok:
            correct_scores.append(best["score"])
            print(f"[OK  ] {question!r}: {best['source']} "
            f"({best['score']:.3f})")
        else:
            print (f"[MISS] {question!r}: expected {' or '.join(sources)}")
            for source, score in ranked:
                print (f"         {score:.3f}  {source}")

    # Final rating with fractions to compare: hits/total            
    print(f"\nTop-1: {top1_hits}/{in_scope}   Top-{top_k}: {topk_hits}/{in_scope}")

    print("\nTop-1 by question kind:") # See which type of question is weakest
    # items() to get key (test_case question kind) and value (list: hits,total) 
    for kind, (hits, total) in by_kind.items(): # Unpacks (kind, [hits,total]) pairs
        print(f"  {kind:<12} {hits}/{total}") # 12 space pads till columns align

    # Choose cutoff by comparing lowest correct guess vs highest OOS guess
    print("\nScore ranges (best result per question):")
    if correct_scores: # Ensure list is not empty for either one
        print(f"  correct top-1:  min {min(correct_scores):.3f}   "
        f"mean {sum(correct_scores) / len(correct_scores):.3f}")
    if out_scores: # If empty, min() and max() will cause crash
        print(f"  out of scope:   max {max(out_scores):.3f}   "
        f"mean {sum(out_scores) / len(out_scores):.3f}")

    # If they overlap (highest OOS >= lowest correct), then no good cutoff
    if correct_scores and out_scores:
        if max(out_scores) >= min(correct_scores):
            print("  -> The ranges overlap: a score cutoff alone would reject "
                  "some valid questions or let nonsense through.")
        else:
            print(f"  -> A cutoff between {max(out_scores):.3f} and "
                  f"{min(correct_scores):.3f} separates them on this test set.")


def main():
    # First load then embed with nomic
    try:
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