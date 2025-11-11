import re
from cleaner import clean_documents
from loader import load_documents

def split_text(text, chunk_size=500, overlap=50):
    """
    Splits the given text into overlapping chunks of given size.
    Example: chunk_size=500, overlap=50 → each new chunk starts 450 chars after the previous.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]

        # Avoid cutting words in half (try to cut at a sentence boundary)
        if end < text_length:
            next_period = text.find('.', end)
            if 0 < next_period - end < 100:
                chunk = text[start:next_period + 1]
                end = next_period + 1

        chunks.append(chunk.strip())
        start = max(end - overlap, 0)

    return chunks


def chunk_documents(cleaned_docs, chunk_size=500, overlap=50):
    """
    Takes cleaned documents and splits each into smaller chunks.
    Returns a list of dicts: {file_name, chunk_id, text}
    """
    chunked_data = []

    for doc in cleaned_docs:
        text = doc.get("clean_text", "")
        chunks = split_text(text, chunk_size, overlap)

        for i, chunk in enumerate(chunks):
            chunked_data.append({
                "file_name": doc["file_name"],
                "chunk_id": i + 1,
                "text": chunk
            })

    return chunked_data


if __name__ == "__main__":
    # Step 1: Load and clean your resume
    docs = load_documents("../data")
    cleaned = clean_documents(docs)

    # Step 2: Chunk them
    chunked_docs = chunk_documents(cleaned, chunk_size=500, overlap=50)

    # Step 3: Print summary
    total_chunks = len(chunked_docs)
    print(f"✅ Created {total_chunks} chunks from {len(cleaned)} document(s).")

    # Step 4: Preview
    for c in chunked_docs[:3]:  # show first 3 chunks
        print(f"\n📄 {c['file_name']} - Chunk {c['chunk_id']}")
        print(c['text'][:300], "...")
        print("-" * 60)