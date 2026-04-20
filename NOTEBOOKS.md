# Educational Notebooks

This directory contains Jupyter notebooks that explore RAG techniques step-by-step, complementing the production code in `src/`.

These notebooks extend the foundational concepts from the Anthropic Academy RAG Course with practical implementations.

## Notebooks

### 001_chunking.ipynb

Document segmentation strategies.

Demonstrates:
- Character-based chunking (fixed-size with overlap)
- Sentence-based chunking (grouping with overlap)
- Section-based chunking (markdown header splitting)

Use cases:
- Understanding how documents are split for retrieval
- Comparing chunking strategies for different document types
- Tuning chunk size and overlap parameters

### 002_embeddings.ipynb

VoyageAI embedding generation.

Demonstrates:
- Client setup with environment variables
- Single and batch embedding generation
- Different input types (document vs. query)
- Using voyage-3-large model

Use cases:
- Understanding semantic embeddings
- Exploring embedding quality for different text
- Preparing embeddings for vector search

### 003_vectordb.ipynb

Custom vector database implementation.

Demonstrates:
- VectorIndex class with distance metrics
- Cosine and euclidean distance calculations
- Vector search and retrieval
- Batch document handling
- Dimension validation

Use cases:
- Understanding vector similarity search
- Learning distance metric implementations
- Building intuition for semantic retrieval
- Basis for src/retrieval.py VectorIndex

### 004_bm25.ipynb

Keyword-based search with BM25 ranking.

Demonstrates:
- BM25 algorithm implementation
- IDF (Inverse Document Frequency) calculation
- Document scoring based on term frequency
- Custom tokenization
- BM25 parameter tuning (k1, b)

Use cases:
- Understanding lexical search methods
- Learning how keyword matching differs from semantic
- Exploring BM25 scoring mechanics
- Basis for src/retrieval.py BM25Index

### 005_hybrid.ipynb

Combining multiple retrieval methods with Reciprocal Rank Fusion.

Demonstrates:
- HybridRetriever class combining indexes
- Reciprocal Rank Fusion algorithm
- Balancing semantic and lexical results
- Multi-index search
- Result merging and ranking

Use cases:
- Understanding hybrid search advantages
- Learning Reciprocal Rank Fusion
- Exploring when to use combined strategies
- Basis for src/retrieval.py HybridRetriever

## Running the Notebooks

### Prerequisites

```bash
pip install -r requirements.txt
pip install jupyter ipython
```

### Start Jupyter

```bash
jupyter notebook
```

### Execution Order

Recommended progression:

1. Start with 001_chunking to understand document segmentation
2. Move to 002_embeddings to see VoyageAI in action
3. Explore 003_vectordb to understand vector similarity
4. Study 004_bm25 for keyword-based approach
5. Combine in 005_hybrid to see the full picture

## Code Structure

Each notebook builds toward the src/ modules:

- 001-002: Chunking and embedding (src/chunker.py, src/embedder.py)
- 003: Vector search (src/retrieval.py VectorIndex)
- 004: Keyword search (src/retrieval.py BM25Index)
- 005: Combined approach (src/retrieval.py HybridRetriever)

## Key Differences: Notebooks vs. src/

### Notebooks
- Educational focus
- Exploratory code
- Step-by-step demonstrations
- Cell-by-cell execution
- Visual outputs

### src/ Modules
- Production code
- Reusable classes
- Type hints and validation
- Error handling
- Integrated systems

## Integration with Application

The notebooks' implementations directly map to src/retrieval.py:

```
notebook                implementation
001_chunking      -->  src/chunker.py
002_embeddings    -->  src/embedder.py
003_vectordb      -->  src/retrieval.py::VectorIndex
004_bm25          -->  src/retrieval.py::BM25Index
005_hybrid        -->  src/retrieval.py::HybridRetriever
```

For production use, use the src/ modules. For learning, reference the notebooks.

## Extending the Notebooks

### Custom Distance Metric

Add to 003_vectordb:

```python
def manhattan_distance(vec1, vec2):
    return sum(abs(p - q) for p, q in zip(vec1, vec2))

vector_index._distance_metric = "manhattan"
vector_index._manhattan_distance = manhattan_distance
```

### Custom Tokenizer

Add to 004_bm25:

```python
import nltk
from nltk.tokenize import word_tokenize

def custom_tokenizer(text):
    return word_tokenize(text.lower())

bm25_index = BM25Index(tokenizer=custom_tokenizer)
```

### Adding More Indexes

Extend 005_hybrid:

```python
class JaccardIndex:
    def search(self, query, k=1):
        # Implement set-based similarity
        pass

retriever = HybridRetriever(bm25_index, vector_index, jaccard_index)
```

## Performance Comparison

From the notebooks, you can observe:

- **VectorIndex** (003): Fast <100ms, good semantics, requires embeddings
- **BM25** (004): Fastest <50ms, exact keywords, no embeddings needed
- **Hybrid** (005): Combines both, ~200ms total, best for mixed queries

Use these insights to choose retrieval strategy for your use case.

## References Within Notebooks

See implementation details:
- VectorIndex distance metrics: 003_vectordb
- BM25 scoring formula: 004_bm25
- RRF algorithm: 005_hybrid

Compare with src/ modules for production patterns.
