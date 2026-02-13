from src.data_loader import load_documents
from src.chunker import chunk_text
from src.embeddings import get_embeddings, build_faiss_index
from src.rag import retrieve, generate_answer


def main():
    print("Loading documents...")
    documents = load_documents()

    if not documents:
        print("No documents found in /data folder.")
        return

    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc))

    print(f"Total chunks created: {len(all_chunks)}")

    print("Generating embeddings (this may take a minute)...")
    embeddings = get_embeddings(all_chunks)

    index = build_faiss_index(embeddings)

    print("RAG system ready.")

    while True:
        query = input("\nAsk a question (type 'exit' to quit): ").strip()

        # Exit condition
        if query.lower() == "exit":
            print("Exiting RAG assistant.")
            break

        # Empty input guard
        if not query:
            print("Please enter a valid question.")
            continue

        try:
            retrieved = retrieve(query, index, all_chunks)
            answer = generate_answer(query, retrieved)
            print("\n" + answer)

        except Exception as e:
            print(f"\nError occurred: {str(e)}")


if __name__ == "__main__":
    main()
