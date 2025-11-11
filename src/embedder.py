import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from chunker import chunk_documents
from cleaner import clean_documents
from loader import load_documents


def generate_embeddings(texts, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Generate embeddings for a list of texts using SentenceTransformer.
    """
    print(f"🔍 Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    print("✅ Model loaded. Generating embeddings...")

    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings


def save_embeddings_to_faiss(embeddings, metadata, save_path="../embeddings/resume_index.faiss"):
    """
    Save embeddings and metadata to FAISS index and a .npy file.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, save_path)
    np.save(save_path.replace(".faiss", "_meta.npy"), metadata)

    print(f"💾 Saved {len(embeddings)} embeddings to {save_path}")


if __name__ == "__main__":
    # 1️⃣ Load, clean, and chunk your résumé
    docs = load_documents("../data")
    cleaned_docs = clean_documents(docs)
    chunked_docs = chunk_documents(cleaned_docs, chunk_size=500, overlap=50)

    print(f"\n📊 Total chunks to embed: {len(chunked_docs)}")

    # 2️⃣ Prepare data for embedding
    texts = [c["text"] for c in chunked_docs]
    metadata = np.array([(c["file_name"], c["chunk_id"]) for c in chunked_docs], dtype=object)

    # 3️⃣ Generate embeddings
    embeddings = generate_embeddings(texts)

    # 4️⃣ Save to FAISS
    save_embeddings_to_faiss(embeddings, metadata)

    print("\n✅ Embedding process complete. Your résumé is now vectorized!")