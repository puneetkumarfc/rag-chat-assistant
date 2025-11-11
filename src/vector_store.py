import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def load_faiss_index(index_path="../embeddings/resume_index.faiss"):
    """
    Loads FAISS index and metadata.
    """
    if not os.path.exists(index_path):
        raise FileNotFoundError("❌ FAISS index not found. Run embedder.py first.")

    index = faiss.read_index(index_path)
    metadata = np.load(index_path.replace(".faiss", "_meta.npy"), allow_pickle=True)

    print(f"✅ Loaded FAISS index with {index.ntotal} vectors.")
    return index, metadata


def embed_query(query, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Generate embedding for the query using the same model.
    """
    model = SentenceTransformer(model_name)
    query_embedding = model.encode([query], normalize_embeddings=True)
    return query_embedding


def search(index, metadata, query_embedding, top_k=3):
    """
    Perform a similarity search on the FAISS index.
    """
    distances, indices = index.search(query_embedding, top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        file_name, chunk_id = metadata[idx]
        results.append({
            "rank": i + 1,
            "file_name": file_name,
            "chunk_id": chunk_id,
            "distance": float(distances[0][i])
        })
    return results


if __name__ == "__main__":
    print("🔎 Loading FAISS index...")
    index, metadata = load_faiss_index()

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name)

    print("\n✅ Ready to query your résumé knowledge base!")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("❓ Ask a question about Puneet's résumé: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 Exiting search.")
            break

        query_embedding = model.encode([query], normalize_embeddings=True)
        distances, indices = index.search(query_embedding, 3)

        print("\n🔍 Top results:")
        for rank, idx in enumerate(indices[0]):
            file_name, chunk_id = metadata[idx]
            print(f"  {rank+1}. {file_name} [Chunk {chunk_id}] (distance: {distances[0][rank]:.4f})")
        print("-" * 60)