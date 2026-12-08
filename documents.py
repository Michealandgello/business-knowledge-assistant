'''
There are plenty python doc parsers online, though this is meant to preserve structure/consistency.
AI understands sentences and paragraph structure so it may help. Additionally, reducing inconsistency 
or mess is less the model has to read. No PDF, better to find one online... was difficult making it last time
'''
import logging # More fitting for file status as it is parsed
import re # regex text navigation (like database searching)
from pathlib import Path # Handling filesystem paths

logger = logging.getLogger(__name__)

# Goes to path of documents.py, then parent folder, then knowledge
knowledge_dir = Path(__file__).parent / "knowledge"

supported_extensions = {".txt", ".md"}
default_chunk_size = 800
default_overlap = 120

# Matches sentence enders and any [\"')\] after them and space after that
# Whitespace includes tabs, newline, and other stuff 
sentence_end = re.compile(r"[.!?][\"')\]]*\s")
whitespace = re.compile(r"\s")

# Read all supported txt files from dirctory. Any 'unreadable' skipped
def load_documents(directory=knowledge_dir):
    
    directory = Path(directory)

    # For non-existant directories
    # Raises the path that was given, through format
    if not directory.is_dir():
        raise FileNotFoundError(f"Knowledge directory not found: {directory}")

    documents=[]

    # All files in the dir recursively (sub of sub folders) in order
    for file_path in sorted(directory.rglob("*")):
        
        if not file_path.is_file():
            continue # Skipping not files (folders, special files, etc)
        if file_path.suffix.lower() not in supported_extensions:
            continue # Go past anything not .txt or .md

        try:
            # utf-8-sig is best for python (and notepad files) 
            text = file_path.read_text(encoding="utf-8-sig").strip()
            # Need to catch if UTF-8-sig doesn't match/work
            # Need to catch if error occurs after opening file (like no perms)
        except (UnicodeDecodeError, OSError) as e:
            logger.warning("Skipping %s: %s", file_path, e)
            continue # Very specific: %s > f"text" in loops. Less overhead/work

        if text:
            documents.append({
                # .relative returns path starting from dir. Sort of like subtraction
                # No identical file names in dictionary: C:/Users/Public to Users/Public
                "source": file_path.relative_to(directory).as_posix(), # Filepath has to be inside dir
                "text": text}) # Posix to reverse slahses for Windows traversal
    
    return documents # Final list

# Remove inconsistent whitetext to make text look clean
def normalize_text(text):
    r"""
    Order matters:
    Line-ending for Windows(\r\n) and classical Linux/Mac(\n) replaced with \n
    Replace space/tabs with one space (" " for \s since \s includes \n)
    Replace space before/after a \n with \n (hi \nhi to hi\nhi)
    Reduces 3+ newlines to only 2 (\n\n), enough to seperate a paragraph
    """

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def _find_break(text, start, end, min_size):
    """
    Best index for chunk to end/cut: Internal helper for chunk_text (preceding underscore)
    Best to cut with as much context as possible but before ending an idea
    So basically: Paragraph break, sentence end, or any farthest \n or whitespace
    """

    # Low=minimum cut limit: Less chunk = less context for AI. 
    # Close to end better: AI could summarize each chunk then combine for summary
    low = start + min_size 

    # 1. Traverse text rfind/backwards: end to low, to cut at paragraphs
    index = text.rfind("\n\n", low, end)
    if index != -1: # Return -1 upon failure to find it, then onto the next
        return index + 2 # Breaks at first \n. +2 to skip newlines then cut

    # 2. Iterate text to find matches in sentence_end (find farthest ending marks)
    last_sentence_end = None
    for match in sentence_end.finditer(text, low, end):
        last_sentence_end = match.end()
    if last_sentence_end: # Loop runs 0 times if no endings, so no return
        return last_sentence_end

    # 3. Whichever higher: the farthest whitespace/newline in text
    index = max(text.rfind(" ", low, end), text.rfind("\n", low, end))
    if index != -1:
        return index + 1

    # 4. Text is just a huge unbroken string: Just cut at end variable
    return end

# Another helper for chunk_text. Decides where next chunk starts
def _snap_to_word_start(text, pos, limit):
    # Chunk pos starts at -overlap from last chunk end, so limit is end
    # Goal is to prevent chunk from starting in the middle of a word

    # If just started or if space behind (on word already), returns
    if pos == 0 or text[pos - 1].isspace():
        return pos

    # Searches text for \s from the position given until end/limit
    match = whitespace.search(text, pos, limit)
    # If no whitespace, return original position
    return match.end() if match else pos # Compact conditional if/else

# Main function that seperates text into chunks
def chunk_text(text, chunk_size=default_chunk_size, overlap=default_overlap):

    # Chunk size of 0 or less makes no sense and would not advance the string
    # Overlap >= chunk_size would make overlap appear before or at start of chunk 
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    # Tidy up text by fixing up whitespaces to prepare to count length
    text = normalize_text(text)
    # Len counts the amount of text, including escape sequences (\n\t\r\")
    length = len(text)

    # If text is small enough to fit in a chunk (or blank), just return it
    if length <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    # Min can't be too small or find_break will prio a way early \n\n
    # Min can't be too big or find_break will have a small window to cut properly 
    min_size = chunk_size // 2 

    while start < length:

        # end = start + chunk_size. Length just stops document end overshooting
        end = min(start + chunk_size, length)

        # Makes sure end position isn't in the middle of a word
        if end < length: # Always true except when at end of doc (or it loops)
            end = _find_break(text, start, end, min_size)
            # Catches the approach of doc end to cleanly set chunk end to doc end 
            if length - end <= overlap:
                end = length

        # Chunk is sectioned so another strip is needed to remove any new whitespaces
        chunk = text[start:end].strip()

        # Add chunk to list
        if chunk: # If, to skip whitespace only chunks
            chunks.append(chunk)

        # Once the end matches the length, loop is finally done
        if end >= length: # end can't ever be greater than length, but just in case
            break

        # Set up for next chunk: Move start forward, subtract overlap, then snap to word
        # max() ensures end - overlap won't be negative at start
        # max() start + 1 makes start always increment even with custom overlap/chunksize   
        next_start = _snap_to_word_start(text, max(end - overlap, start + 1), end)
        start = next_start if next_start > start else end # Always progresses

    return chunks # Chunks is a list of strings

# Loads documents then divides them into chunks (chunk_text) for ai model
def process_documents(chunk_size=default_chunk_size, overlap=default_overlap):

    documents = load_documents() # Documents is a list of dictionaries
    all_chunks = []

    # Outer loop stops at each dictionary/txt file of list 
    for document in documents:
        # Dictionaries saved as keys "source" and "text". Using the text for chunking
        chunks = chunk_text(document["text"], chunk_size, overlap)

        # Inner loop traverses each chunk of the txt file
        for index, chunk in enumerate(chunks):
            # Structured for enumerate to give 2-item tuples (index, chunk)
            
            # Always unique id. Important for future vector searching
            all_chunks.append({
                "id": f"{document['source']}::{index}", # source & chunk_id
                "source": document["source"], # Filename (and path if subfolder)
                "chunk_id": index, # How many chunks into document is this
                "text": chunk # The actual text
            })

    return all_chunks

if __name__ == "__main__":

    # Need to set logger up in order to work
    logging.basicConfig(level=logging.INFO)

    chunks = process_documents()

    print(f"Documents directory: {knowledge_dir}")
    print(f"Total chunks created: {len(chunks)}")

    for chunk in chunks:
        
        print("\n" + "=" * 60) # Sectioning off
        print(f"ID: {chunk['id']}") # Naming the chunk
        print(f"Content: {chunk['text']}") # Print chunk