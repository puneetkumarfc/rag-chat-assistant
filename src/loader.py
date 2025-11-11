import os
import docx
import PyPDF2

# Function to load text documents from data directory
# Returns a list of document contents
# Allowed file types: .txt, .docx, .pdf
def load_documents(data_path="data"):
    """Reads .txt, .docx, and .pdf files from the data folder and extracts text content."""
    documents = []

    for filename in os.listdir(data_path):
        file_path = os.path.join(data_path, filename)

        # Skip hidden or unsupported files
        if not os.path.isfile(file_path) or filename.startswith("~"):
            continue

        text = ""

        try:
            if filename.endswith(".txt"):
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                    text = file.read()

            elif filename.endswith(".docx"):
                doc = docx.Document(file_path)
                full_text = [para.text for para in doc.paragraphs]
                text = "\n".join(full_text)

            elif filename.endswith(".pdf"):
                with open(file_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    full_text = [page.extract_text() or "" for page in reader.pages]
                    text = "\n".join(full_text)

            else:
                print(f"Skipping unsupported file: {filename}")
                continue

            documents.append({
                "file_name": filename,
                "path": file_path,
                "text": text.strip()
            })

        except Exception as e:
            print(f"Error reading {filename}: {e}")
            continue

    print(f"Loaded {len(documents)} document(s) from {data_path}")
    return documents


if __name__ == "__main__":
    docs = load_documents("../data")
    print(f"\n✅ Loaded {len(docs)} document(s).")

    for d in docs:
        print(f"- {d['file_name']} → {len(d['text'])} characters")