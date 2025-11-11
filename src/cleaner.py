import re
from loader import load_documents

def clean_text(text: str) -> str:
    """Cleans and normalizes extracted text."""
    
    # Remove multiple newlines and tabs
    text = re.sub(r'[\r\n\t]+', ' ', text)

    # Replace multiple spaces with a single space
    text = re.sub(r'\s{2,}', ' ', text)

    # Remove any non-printable or weird characters
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # Strip leading and trailing spaces
    text = text.strip()

    return text


def clean_documents(documents):
    """
    Takes list of documents from loader.py and returns cleaned versions.
    Each document is a dict: { file_name, path, text }
    """
    cleaned_docs = []
    for doc in documents:
        cleaned_docs.append({
            "file_name": doc["file_name"],
            "path": doc["path"],
            "clean_text": clean_text(doc["text"])
        })
    return cleaned_docs


if __name__ == "__main__":
    # Load raw documents (your resume)
    docs = load_documents("../data")

    # Clean them
    cleaned = clean_documents(docs)

    # Print results
    print(f"✅ Cleaned {len(cleaned)} document(s).")

    for d in cleaned:
        print(f"\n📄 {d['file_name']} (cleaned):")
        print(d["clean_text"][:600])  # print first 600 characters
        print("\n--- End of Preview ---\n")