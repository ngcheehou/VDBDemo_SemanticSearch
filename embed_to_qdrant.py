import os
import pyodbc
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import uuid

# Configuration
SQL_SERVER = r"CHEEHOU\SQLEXPRESS"
DATABASE = "VDB_Demo"
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "offerings"
EMBEDDING_MODEL = "BAAI/bge-m3"
VECTOR_SIZE = 1024  # Dimension for BGE-M3 model

def connect_to_sql_server():
    """Connect to SQL Server using Windows Authentication"""
    connection_string = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={SQL_SERVER};"
        f"DATABASE={DATABASE};"
        f"Trusted_Connection=yes;"
    )
    try:
        conn = pyodbc.connect(connection_string)
        print(f"✓ Connected to SQL Server: {SQL_SERVER}/{DATABASE}")
        return conn
    except Exception as e:
        print(f"✗ Error connecting to SQL Server: {e}")
        raise

def fetch_products(conn) -> List[Dict]:
    """Fetch all products from the Products table"""
    cursor = conn.cursor()
    cursor.execute("""
        SELECT ProductID, ProductName, Category, ProductDescription
        FROM Products
    """)

    products = []
    for row in cursor.fetchall():
        product = {
            'id': row.ProductID,
            'name': row.ProductName,
            'category': row.Category or '',
            'description': row.ProductDescription or '',
            'type': 'product'
        }
        products.append(product)

    print(f"✓ Fetched {len(products)} products")
    return products

def fetch_offerings(conn) -> List[Dict]:
    """Fetch all offerings from the Offerings table"""
    cursor = conn.cursor()
    cursor.execute("""
        SELECT ServiceID, ServiceName, Category, ServiceDescription
        FROM Offerings
    """)

    offerings = []
    for row in cursor.fetchall():
        offering = {
            'id': row.ServiceID,
            'name': row.ServiceName,
            'category': row.Category or '',
            'description': row.ServiceDescription or ''
        }
        offerings.append(offering)

    print(f"✓ Fetched {len(offerings)} offerings")
    return offerings

def create_text_for_embedding(item: Dict) -> str:
    """Combine all fields into a single text for embedding"""
    text_parts = [
        f"Service: {item['name']}",
        f"Category: {item['category']}" if item['category'] else "",
        f"Description: {item['description']}" if item['description'] else ""
    ]
    # Filter out empty parts
    text_parts = [part for part in text_parts if part]
    return " | ".join(text_parts)

def generate_embeddings(items: List[Dict], model: SentenceTransformer) -> List[Dict]:
    """Generate embeddings for all items using BGE-M3 model"""
    texts = [create_text_for_embedding(item) for item in items]

    print(f"Generating embeddings for {len(texts)} items using {EMBEDDING_MODEL}...")

    # Generate embeddings in batches for efficiency
    batch_size = 32
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        embeddings = model.encode(batch_texts, batch_size=batch_size, show_progress_bar=True)
        all_embeddings.extend(embeddings)
        print(f"  Processed {min(i + batch_size, len(texts))}/{len(texts)} items...")

    # Attach embeddings to items
    for i, item in enumerate(items):
        item['embedding'] = all_embeddings[i].tolist()
        item['text'] = texts[i]  # Store the combined text

    print(f"✓ Generated {len(items)} embeddings")
    return items

def setup_qdrant_collection(qdrant_client: QdrantClient):
    """Create or recreate the Qdrant collection"""
    # Check if collection exists
    collections = qdrant_client.get_collections().collections
    collection_exists = any(col.name == COLLECTION_NAME for col in collections)

    if collection_exists:
        print(f"Collection '{COLLECTION_NAME}' already exists. Recreating...")
        qdrant_client.delete_collection(COLLECTION_NAME)

    # Create collection
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )
    print(f"✓ Created collection: {COLLECTION_NAME}")

def upload_to_qdrant(qdrant_client: QdrantClient, items: List[Dict]):
    """Upload embeddings and metadata to Qdrant"""
    points = []

    for idx, item in enumerate(items):
        # Create a unique ID for each point
        point_id = str(uuid.uuid4())

        # Prepare payload (all metadata except embedding)
        payload = {
            'service_id': item['id'],
            'name': item['name'],
            'category': item['category'],
            'description': item['description'],
            'text': item['text']
        }

        point = PointStruct(
            id=point_id,
            vector=item['embedding'],
            payload=payload
        )
        points.append(point)

    # Upload in batches
    batch_size = 100
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )
        print(f"✓ Uploaded batch {i//batch_size + 1} ({len(batch)} items)")

    print(f"✓ Total items uploaded: {len(points)}")

def main():
    """Main execution function"""
    print("=" * 60)
    print("VDB Embedding Script - Offerings")
    print("=" * 60)

    # Load BGE-M3 embedding model
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    print("(This may take a few minutes on first run to download the model)")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"✓ Model loaded successfully")

    # Initialize Qdrant client
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    print(f"✓ Connected to Qdrant: {QDRANT_HOST}:{QDRANT_PORT}")

    # Connect to SQL Server and fetch data
    conn = connect_to_sql_server()

    try:
        offerings = fetch_offerings(conn)

        print(f"\n✓ Total offerings to embed: {len(offerings)}")

        if len(offerings) == 0:
            print("✗ No data found in Offerings table. Exiting.")
            return

        # Generate embeddings
        print("\n" + "=" * 60)
        items_with_embeddings = generate_embeddings(offerings, model)

        # Setup Qdrant collection
        print("\n" + "=" * 60)
        setup_qdrant_collection(qdrant_client)

        # Upload to Qdrant
        print("\n" + "=" * 60)
        upload_to_qdrant(qdrant_client, items_with_embeddings)

        # Summary
        print("\n" + "=" * 60)
        print("✓ Embedding complete!")
        print(f"  Collection: {COLLECTION_NAME}")
        print(f"  Total offerings embedded: {len(offerings)}")
        print("=" * 60)

    finally:
        conn.close()
        print("\n✓ SQL Server connection closed")

if __name__ == "__main__":
    main()
