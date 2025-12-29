# VDB Embedding Script

This script embeds data from SQL Server Offerings table into a Qdrant vector database using the BAAI/bge-m3 embedding model.

## Prerequisites

1. **Python 3.8+** installed
2. **ODBC Driver 17 for SQL Server** installed
3. **Qdrant** running locally on port 6333
4. **GPU recommended** (but CPU works too) for faster embeddings

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install ODBC Driver for SQL Server

If not already installed:

**Windows:**
- Download from: https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server
- Install "ODBC Driver 17 for SQL Server"

**Linux/WSL:**
```bash
curl https://packages.microsoft.com/keys/microsoft.asc | sudo apt-key add -
curl https://packages.microsoft.com/config/ubuntu/$(lsb_release -rs)/prod.list | sudo tee /etc/apt/sources.list.d/mssql-release.list
sudo apt-get update
sudo ACCEPT_EULA=Y apt-get install -y msodbcsql17
```

### 3. Start Qdrant

Using Docker:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

Or install locally: https://qdrant.tech/documentation/quick-start/

## Usage

Run the script:

```bash
python embed_to_qdrant.py
```

**Note:** On first run, the script will download the BAAI/bge-m3 model (~2.2GB). This is a one-time download and will be cached locally.

## What the Script Does

1. Connects to SQL Server `CHEEHOU\SQLEXPRESS`, database `VDB_Demo`
2. Fetches all records from `Offerings` table
3. Combines all columns into searchable text
4. Loads the BAAI/bge-m3 embedding model locally
5. Generates embeddings using the BGE-M3 model (runs locally, no API needed)
6. Creates/recreates Qdrant collection named `offerings`
7. Uploads all vectors with metadata including:
   - `service_id`: The ServiceID from the database
   - `name`: ServiceName
   - `category`: Category field
   - `description`: ServiceDescription
   - `text`: Combined text used for embedding

## Collection Details

- **Collection Name:** `offerings`
- **Embedding Model:** BAAI/bge-m3 (multilingual, state-of-the-art)
- **Vector Dimension:** 1024
- **Distance Metric:** Cosine similarity
- **Runs locally:** No API keys or external services needed

## Querying the Collection

### VDB Semantic Search

The power of vector databases - search by meaning, not just keywords:

Example using Python:

```python
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Initialize clients
qdrant_client = QdrantClient(host="localhost", port=6333)
model = SentenceTransformer("BAAI/bge-m3")

# Generate embedding for search query
query = "help me grow my business"
query_embedding = model.encode([query])[0]

# Search
results = qdrant_client.search(
    collection_name="offerings",
    query_vector=query_embedding.tolist(),
    limit=10
)

# Print results
for result in results:
    print(f"Score: {result.score:.4f}")
    print(f"Service: {result.payload['name']}")
    print(f"Category: {result.payload['category']}")
    print(f"Description: {result.payload['description']}")
    print("-" * 60)
```

### Interactive Search

Run the query interface:

```bash
python query_qdrant.py
```

Then simply enter your queries:
```
Enter your search query: help me grow my business
```

The VDB will find semantically related offerings like "Digital Marketing Services", "SEO Consulting", "Business Analytics" even though your query doesn't contain those exact words!

**Example searches:**
- "I need help with social media" → Finds social media marketing services
- "increase website traffic" → Finds SEO, content marketing, digital advertising
- "make my brand look professional" → Finds branding, design, creative services

## Troubleshooting

**Connection Error to SQL Server:**
- Verify SQL Server is running
- Check Windows Authentication is enabled
- Ensure ODBC Driver 17 is installed

**Qdrant Connection Error:**
- Ensure Qdrant is running on port 6333
- Check: `curl http://localhost:6333/collections`

**Model Loading Error:**
- Ensure you have enough disk space (~2.2GB for model download)
- Check internet connection for first-time model download
- If using GPU, ensure CUDA is properly installed

**Out of Memory Error:**
- Reduce batch_size in the script (default is 32)
- Use CPU instead of GPU by setting `use_fp16=False`
- Process data in smaller chunks
"# VDBDemo_SemanticSearch" 
