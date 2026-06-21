# vector-db — Vector Database with HNSW Index

A **production-grade vector database** built from scratch in Go, implementing the **Hierarchical Navigable Small World (HNSW)** algorithm for approximate nearest neighbor (ANN) search. Designed for embedding-based similarity search in AI/ML applications.

[![CI](https://github.com/Nitaiz123/vector-db/actions/workflows/ci.yml/badge.svg)](https://github.com/Nitaiz123/vector-db/actions)
[![Go](https://img.shields.io/badge/go-1.22+-00ADD8)](https://go.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Architecture

```
                     ┌─────────────────────────────────────────────┐
                     │              Vector DB                        │
                     │                                              │
HTTP Client          │  ┌──────────┐     ┌────────────────────────┐ │
    │                │  │   HTTP   │     │      Collection         │ │
    │ POST /search   │  │   API    │────▶│                        │ │
    │────────────────▶  │ (REST)   │     │  ┌──────────────────┐  │ │
    │                │  └──────────┘     │  │   HNSW Index     │  │ │
    │◀────────────────│                  │  │                  │  │ │
    │  [{id, score}] │                  │  │  Layer 3: ●      │  │ │
                     │                  │  │  Layer 2: ●──●   │  │ │
                     │                  │  │  Layer 1: ●──●──●│  │ │
                     │                  │  │  Layer 0: all    │  │ │
                     │                  │  └──────────────────┘  │ │
                     │                  │  ┌──────────────────┐  │ │
                     │                  │  │  Metadata Store  │  │ │
                     │                  │  │  (JSON payloads) │  │ │
                     │                  │  └──────────────────┘  │ │
                     │                  │  ┌──────────────────┐  │ │
                     │                  │  │   WAL (JSONL)    │  │ │
                     │                  │  └──────────────────┘  │ │
                     │                  └────────────────────────┘ │
                     └─────────────────────────────────────────────┘
```

---

## HNSW Algorithm

HNSW builds a **multi-layer proximity graph** where:
- **Layer 0** contains all N nodes with dense M connections each
- **Higher layers** contain exponentially fewer nodes (skip-list structure)
- **Search** descends greedily from the top layer, using the closest node as entry point for the next layer

| Complexity | Value |
|-----------|-------|
| Insert | O(M · log N) |
| Search | O(log N) average |
| Memory | O(N · M · layers) |
| Recall@10 | **100%** (128-dim, N=500, ef=100) |

### Hyperparameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `M` | 16 | Connections per node per layer. Higher = better recall, more memory |
| `ef_construction` | 200 | Candidate list size during insert. Higher = better graph quality |
| `ef_search` | 50 | Candidate list size during search. Higher = better recall, slower |

---

## Distance Metrics

| Metric | Use Case |
|--------|---------|
| `cosine` | Text embeddings (OpenAI, sentence-transformers) |
| `euclidean` | Image embeddings, spatial data |
| `dot_product` | Normalized vectors, recommendation systems |

---

## API Reference

### Create a Collection

```bash
curl -X POST http://localhost:6333/collections \
  -H "Content-Type: application/json" \
  -d '{
    "name": "embeddings",
    "dimension": 1536,
    "metric": "cosine",
    "m": 16,
    "ef_construction": 200,
    "ef_search": 50
  }'
```

### Insert a Vector

```bash
curl -X POST http://localhost:6333/collections/embeddings/vectors \
  -H "Content-Type: application/json" \
  -d '{
    "values": [0.1, 0.2, ...],
    "metadata": {"text": "Hello world", "source": "doc-1"}
  }'
```

### Nearest Neighbor Search

```bash
curl -X POST http://localhost:6333/collections/embeddings/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": [0.1, 0.2, ...],
    "k": 10,
    "filter": {"source": "doc-1"},
    "include_values": false
  }'
```

Response:
```json
{
  "results": [
    {"id": 42, "distance": 0.012, "score": 0.988, "metadata": {"text": "Hello world"}},
    ...
  ],
  "count": 10,
  "latency_ms": 0.43
}
```

---

## Running Locally

```bash
git clone https://github.com/Nitaiz123/vector-db.git
cd vector-db
go build -o vector-db ./cmd/server
./vector-db --addr :6333 --data-dir ./data
```

## Running Tests

```bash
go test ./tests/... -v
```

---

## Project Structure

```
vector-db/
├── cmd/server/main.go           # Entry point
├── internal/
│   ├── hnsw/hnsw.go             # HNSW index (insert, search, delete)
│   ├── store/store.go           # Collection + DB layer + WAL
│   └── api/server.go            # HTTP REST API
└── tests/vectordb_test.go       # 21 tests (distance, HNSW, store, API)
```

---

## Comparison with Production Vector DBs

| Feature | This Project | Pinecone | Weaviate | Qdrant |
|---------|-------------|---------|---------|--------|
| HNSW Index | ✅ | ✅ | ✅ | ✅ |
| Metadata Filtering | ✅ | ✅ | ✅ | ✅ |
| Multiple Distance Metrics | ✅ | ✅ | ✅ | ✅ |
| WAL Persistence | ✅ | ✅ | ✅ | ✅ |
| Distributed Sharding | ❌ | ✅ | ✅ | ✅ |
| GPU Acceleration | ❌ | ✅ | ❌ | ❌ |

---

## License

MIT — see [LICENSE](LICENSE)
