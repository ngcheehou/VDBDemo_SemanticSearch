from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Configuration
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "offerings"
EMBEDDING_MODEL = "BAAI/bge-m3"

def search_offerings(query: str, limit: int = 10):
    """
    Search the offerings collection using semantic search

    Args:
        query: Search query string
        limit: Number of results to return
    """
    print("=" * 60)
    print(f"Searching for: '{query}'")
    print("=" * 60)

    # Initialize clients
    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # Generate query embedding
    print("Generating query embedding...")
    query_embedding = model.encode([query])[0]

    # Search Qdrant
    print("Searching Qdrant...")
    results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding.tolist(),
        limit=limit
    )

    # Display results
    print(f"\n✓ Found {len(results)} results:\n")

    if len(results) == 0:
        print("No results found. The collection might be empty.")
        return

    for i, result in enumerate(results, 1):
        print(f"Result {i}:")
        print(f"  Score: {result.score:.4f}")
        print(f"  Service: {result.payload['name']}")
        print(f"  Category: {result.payload.get('category', 'N/A')}")
        print(f"  Description: {result.payload.get('description', 'N/A')[:100]}...")
        print("-" * 60)

def main():
    """Interactive search interface"""
    print("=" * 60)
    print("Offerings Search")
    print("VDB Semantic Search Demo")
    print("=" * 60)
    print("Press Ctrl+C to exit")
    print("=" * 60)

    while True:
        try:
            query = input("\nEnter your search query: ").strip()

            if not query:
                print("Query cannot be empty.")
                continue

            # Always return 10 results
            limit = 10

            # VDB semantic search
            search_offerings(query, limit)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n✗ Error during search: {e}")
            print("Make sure:")
            print("  - Qdrant is running on localhost:6333")
            print("  - The collection 'offerings' exists")
            print("  - You've run embed_to_qdrant.py first")

if __name__ == "__main__":
    main()
