# Docling Azure RAG Pipeline

> A robust RAG (Retrieval-Augmented Generation) pipeline that converts documents using [Docling](https://github.com/DS4SD/docling), chunks them with hybrid strategies, and indexes them into Azure AI Search with semantic and vector capabilities.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Docling](https://img.shields.io/badge/Docling-2.73%2B-green)
![Azure](https://img.shields.io/badge/Azure-AI%20Search-0078D4)

## Overview

This project provides a complete end-to-end pipeline to ingest documents (PDF, Markdown, etc.), process them using state-of-the-art parsing (Docling), and make them searchable via Azure AI Search. It handles the entire lifecycle from document conversion to indexing, enabling high-quality retrieval for LLM applications.

## Features

- **Advanced Document Parsing**: Utilizes `Docling` for high-fidelity document conversion supporting multiple formats (PDF, Markdown).
- **Hybrid Chunking**: Implements `HybridChunker` with `tiktoken` for intelligent, token-aware chunking that preserves semantic context.
- **Detailed Analytics**: Generates comprehensive statistics on chunk distribution and token counts (min, max, avg) to optimize RAG performance.
- **Metadata Handling**: Automatically reads sidecar `.metadata` files to enrich search indexes with custom fields (e.g., `in_id`, `url`, `manager`, `type`).
- **Azure Integration**: Seamlessly connects with Azure Blob Storage for intermediate storage and Azure AI Search for indexing.
- **Vector & Semantic Search**: Configures HNSW vector profiles and semantic configurations (English/Portuguese) for optimal retrieval.
- **Automated Indexing**: Creates and runs Indexers, Skillsets (with Azure OpenAI Embeddings), and Data Sources automatically.

## Architecture

```mermaid
graph TD
    A[Local Docs] -->|1. Parse & Convert| B(Docling Converter)
    B -->|2. Hybrid Chunking & Stats| C(JSONL Chunks)
    C -->|3. Upload| D[Azure Blob Storage]
    D -->|4. Indexer Pull| E[Azure AI Search]
    E -->|5. Vectorize| F[Azure OpenAI Embeddings]
    F -->|6. Index| G[Search Index]
```

## Prerequisites

- **Python 3.11+**
- **Azure Subscription** with resources:
    - **Azure AI Search Service** (Basic or higher recommended for semantic search)
    - **Azure Blob Storage Account**
    - **Azure OpenAI Service** (for embeddings, e.g., `text-embedding-3-small`)
- **[uv](https://github.com/astral-sh/uv)** (Recommended) or `pip`

## Installation

We recommend using `uv` for lightning-fast dependency management.

### Using uv (Recommended)

```bash
# 1. Clone the repository
git clone <repository-url>
cd docling_azure

# 2. Sync dependencies
uv sync
```

### Using pip

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Configuration

1. Copy the example environment file:
    ```bash
    cp .env.example .env
    ```

2. Edit `.env` with your Azure credentials. The pipeline expects the following variables:

| Variable | Description |
|----------|-------------|
| `AZURE_SEARCH_ENDPOINT` | URL of your Azure AI Search service |
| `AZURE_SEARCH_KEY` | Admin key for Azure AI Search |
| `AZURE_SEARCH_INDEX_NAME` | Name for the search index (e.g., `docling-index`) |
| `AZURE_SEARCH_INDEXER_NAME` | Name for the indexer |
| `AZURE_SEARCH_DATASOURCE_NAME` | Name for the datasource |
| `AZURE_SEARCH_SKILLSET_NAME` | Name for the skillset |
| `AZURE_SEARCH_SEMANTIC_CONFIG` | Name for the semantic configuration |
| `AZURE_SEARCH_VECTOR_PROFILE` | Name for the vector profile |
| `AZURE_SEARCH_HNSW_CONFIG` | Name for the HNSW algorithm config |
| `AZURE_STORAGE_CONNECTION_STRING` | Connection string for Blob Storage |
| `AZURE_STORAGE_CONTAINER_NAME` | Name of the container to store JSONL files |
| `JSONL_FILENAME` | Name of the output JSONL file (e.g., `output.jsonl`) |
| `AZURE_OPENAI_ENDPOINT` | URL of your Azure OpenAI service |
| `AZURE_OPENAI_KEY` | Key for Azure OpenAI |

*Note: Ensure your Azure OpenAI model deployment name matches the code default (`text-embedding-3-small`) or update the code if needed.*

## Usage

1. **Prepare Documents**: Place your source documents (e.g., `.pdf`, `.md`) in the `docs/` directory.
   - Optionally, add sidecar metadata files (e.g., `document.metadata` for `document.pdf`) containing a Python dictionary with fields like `url`, `manager`, `type`.

2. **Run the Pipeline**:
    ```bash
    # Using uv
    uv run pipeline_rag_azure.py

    # Using python directly
    python pipeline_rag_azure.py
    ```

3. **Monitor Output**:
   - The script will log the processing status of each file.
   - **Chunk Analysis**: At the end of the process, a detailed report of chunk sizes and token distribution will be displayed in the logs.

4. **Verify Index**: Check your Azure AI Search portal to see the newly created index and populated documents.

## Project Structure

- `pipeline_rag_azure.py`: Main orchestration script containing all logic for parsing, chunking, uploading, and indexing.
- `docs/`: Input directory for source documents.
- `blobs/`: Output directory where processed JSONL files are generated.
- `requirements.txt`: Python package dependencies.
- `.env`: Configuration file (excluded from git).

## License

MIT
