import os
import json
import logging
import tiktoken
import glob
import ast
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from dotenv import load_dotenv

# Bibliotecas do Docling
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

# Bibliotecas Azure Storage
from azure.storage.blob import BlobServiceClient

# Bibliotecas Azure Search
from azure.core.credentials import AzureKeyCredential
from azure.search.documents.indexes import (
    SearchIndexClient,
    SearchIndexerClient,
)
from azure.search.documents.indexes.models import (
    SearchIndex,
    SimpleField,
    SearchField,
    SearchFieldDataType,
    SearchableField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    SemanticSearch,
    SemanticConfiguration,
    SemanticPrioritizedFields,
    SemanticField,
    SearchIndexer,
    SearchIndexerDataContainer,
    SearchIndexerDataSourceConnection,
    SearchIndexerDataSourceType,
    SearchIndexerSkillset,
    AzureOpenAIEmbeddingSkill,
    InputFieldMappingEntry,
    OutputFieldMappingEntry,
    FieldMapping,
)

# --- CONFIGURAÇÃO DE LOGGING ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger(__name__)


# --- CONFIGURATION ---
@dataclass
class PipelineConfig:
    """Centraliza a configuração da pipeline."""

    search_endpoint: str
    search_key: str
    index_name: str
    indexer_name: str
    datasource_name: str
    skillset_name: str
    semantic_config_name: str
    vector_profile_name: str
    hnsw_config_name: str
    storage_conn_str: str
    blob_container_name: str
    jsonl_filename: str
    openai_endpoint: str
    openai_key: str
    embedding_deployment: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Carrega configurações das variáveis de ambiente."""
        load_dotenv()

        required_vars = [
            "AZURE_SEARCH_ENDPOINT",
            "AZURE_SEARCH_KEY",
            "AZURE_SEARCH_INDEX_NAME",
            "AZURE_SEARCH_INDEXER_NAME",
            "AZURE_SEARCH_DATASOURCE_NAME",
            "AZURE_SEARCH_SKILLSET_NAME",
            "AZURE_SEARCH_SEMANTIC_CONFIG",
            "AZURE_SEARCH_VECTOR_PROFILE",
            "AZURE_SEARCH_HNSW_CONFIG",
            "AZURE_STORAGE_CONNECTION_STRING",
            "AZURE_STORAGE_CONTAINER_NAME",
            "JSONL_FILENAME",
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_KEY",
        ]

        # Validação simples
        missing = [var for var in required_vars if not os.getenv(var)]
        if missing:
            raise ValueError(f"Faltando variáveis de ambiente: {missing}")

        return cls(
            search_endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
            search_key=os.environ["AZURE_SEARCH_KEY"],
            index_name=os.environ["AZURE_SEARCH_INDEX_NAME"],
            indexer_name=os.environ["AZURE_SEARCH_INDEXER_NAME"],
            datasource_name=os.environ["AZURE_SEARCH_DATASOURCE_NAME"],
            skillset_name=os.environ["AZURE_SEARCH_SKILLSET_NAME"],
            semantic_config_name=os.environ["AZURE_SEARCH_SEMANTIC_CONFIG"],
            vector_profile_name=os.environ["AZURE_SEARCH_VECTOR_PROFILE"],
            hnsw_config_name=os.environ["AZURE_SEARCH_HNSW_CONFIG"],
            storage_conn_str=os.environ["AZURE_STORAGE_CONNECTION_STRING"],
            blob_container_name=os.environ["AZURE_STORAGE_CONTAINER_NAME"],
            jsonl_filename=os.environ["JSONL_FILENAME"],
            openai_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            openai_key=os.environ["AZURE_OPENAI_KEY"],
        )


# --- FUNÇÕES AUXILIARES ---


def get_openai_token_len(text: str) -> int:
    """Calcula tokens usando o encoding cl100k_base."""
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def sanitize_id(text_id: str) -> str:
    """Azure Search IDs só aceitam letras, números, traços e underscores."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text_id)


def get_metadata_for_file(file_path: str) -> dict:
    """Lê o arquivo de metadados sidecar."""
    base_path, _ = os.path.splitext(file_path)
    metadata_path = f"{base_path}.metadata"

    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                return ast.literal_eval(f.read())
        except Exception as e:
            logger.warning(f"Erro ao ler metadata de {file_path}: {e}")
            return {}

    logger.warning(
        f"⚠️ METADATA NÃO ENCONTRADO PARA: {os.path.basename(file_path)}"
    )
    return {}


# --- PROCESSAMENTO DE DOCUMENTOS ---


def create_chunk_entry(
    chunk: Any, i: int, metadata: dict, filename: str
) -> Dict[str, Any]:
    """Cria uma entrada formatada para o JSONL."""
    in_id = metadata.get("in_id", "")
    safe_id = sanitize_id(f"{in_id}_chunk_{i}")

    headings = chunk.meta.headings
    hierarchy = " > ".join(headings) if headings else "Geral"
    semantic_title = f"{in_id} - {hierarchy}"

    return {
        "id": safe_id,
        "content": chunk.text,
        "semantic_title": semantic_title,
        "in_id": in_id,
        "manager": metadata.get("manager", ""),
        "url": metadata.get("url", ""),
        "type": metadata.get("type", ""),
        "last_update": metadata.get("last_update", ""),
        "source_file": filename,
        "metadata": json.dumps(
            chunk.meta.export_json_dict(), ensure_ascii=False
        ),
    }


def process_single_file(file_path: str, blobs_dir: str) -> Optional[str]:
    """Processa um único arquivo e gera seu JSONL correspondente."""
    try:
        filename = os.path.basename(file_path)
        logger.info(f"Processando: {filename}")

        metadata = get_metadata_for_file(file_path)
        if "in_id" not in metadata:
            metadata["in_id"] = os.path.splitext(filename)[0]

        jsonl_name = f"{metadata['in_id']}.jsonl"
        jsonl_path = os.path.join(blobs_dir, jsonl_name)

        converter = DocumentConverter()
        result = converter.convert(file_path)

        chunker = HybridChunker(
            tokenizer_func=get_openai_token_len,
            max_tokens=1024,
            merge_peers=True,
        )
        chunks = list(chunker.chunk(result.document))
        logger.info(f"  -> Gerados {len(chunks)} chunks.")

        with open(jsonl_path, "w", encoding="utf-8") as f_out:
            for i, chunk in enumerate(chunks):
                entry = create_chunk_entry(chunk, i, metadata, filename)
                f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return jsonl_path

    except Exception as e:
        logger.error(f"Erro ao processar arquivo {file_path}: {e}")
        return None


def concatenate_jsonls(jsonl_paths: List[str], output_final: str):
    """Concatena múltiplos arquivos JSONL em um único arquivo final."""
    logger.info("--- Concatenando arquivos JSONL ---")
    with open(output_final, "w", encoding="utf-8") as f_final:
        for path in jsonl_paths:
            with open(path, "r", encoding="utf-8") as f_in:
                for line in f_in:
                    f_final.write(line)
    logger.info(f"Arquivo final gerado: {output_final}")


def get_jsonl_stats(jsonl_path: str) -> Dict[str, Any]:
    """Calcula estatísticas do arquivo JSONL."""
    stats = {
        "total_tokens": 0,
        "chunk_sizes": [],
        "preview_chunks": []
    }

    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except Exception:
        encoding = tiktoken.get_encoding("gpt2")  # Fallback

    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                try:
                    entry = json.loads(line)
                    content = entry.get("content", "")
                    tokens = encoding.encode(content)
                    count = len(tokens)

                    stats["total_tokens"] += count
                    stats["chunk_sizes"].append(count)

                    if i < 3:
                        stats["preview_chunks"].append({
                            "index": i,
                            "tokens": count,
                            "chars": len(content),
                            "preview": content[:100]
                        })
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        logger.error(f"Erro ao calcular estatísticas: {e}")

    return stats


def log_jsonl_stats(stats: Dict[str, Any]):
    """Exibe as estatísticas calculadas no log."""
    chunk_sizes = stats["chunk_sizes"]
    if not chunk_sizes:
        logger.warning("Nenhum chunk válido encontrado para análise.")
        return

    logger.info("=" * 40)
    logger.info("--- ANÁLISE DOS CHUNKS ---")
    logger.info("=" * 40)

    for chunk in stats["preview_chunks"]:
        logger.info(f"\n--- Chunk {chunk['index']} ---")
        logger.info(f"Tokens: {chunk['tokens']}")
        logger.info(f"Caracteres: {chunk['chars']}")
        logger.info(f"Preview: {chunk['preview']}...")

    avg = stats["total_tokens"] / len(chunk_sizes)
    logger.info("=" * 40)
    logger.info("--- ESTATÍSTICAS ---")
    logger.info("=" * 40)
    logger.info(f"Total chunks: {len(chunk_sizes)}")
    logger.info(f"Total tokens: {stats['total_tokens']}")
    logger.info(f"Média tokens/chunk: {avg:.1f}")
    logger.info(f"Min tokens: {min(chunk_sizes)}")
    logger.info(f"Max tokens: {max(chunk_sizes)}")

    # Distribuição
    ranges = [
        (0, 128), (128, 256), (256, 384),
        (384, 512), (512, 1024), (1024, 99999),
    ]
    logger.info("\nDistribuição de Tokens:")
    for start, end in ranges:
        count = sum(1 for size in chunk_sizes if start <= size < end)
        if count > 0:
            label = f"{start}-{end}" if end < 99999 else f"{start}+"
            logger.info(f"  {label.ljust(10)}: {count} chunks")


def analyze_jsonl_stats(jsonl_path: str):
    """Função wrapper para calcular e exibir estatísticas."""
    if not os.path.exists(jsonl_path):
        return
    stats = get_jsonl_stats(jsonl_path)
    log_jsonl_stats(stats)


def process_documents(input_dir: str, output_final_jsonl: str):
    """Orquestra o processamento de todos os documentos."""
    logger.info(f"--- FASE 1: Processando documentos em {input_dir} ---")

    files = glob.glob(os.path.join(input_dir, "*.md")) + glob.glob(
        os.path.join(input_dir, "*.pdf")
    )
    # Suporte a TXT opcional:
    # files += glob.glob(os.path.join(input_dir, "*.txt"))

    if not files:
        logger.warning(f"Nenhum arquivo encontrado em {input_dir}")
        return

    logger.info(
        f"Encontrados {len(files)} arquivos: "
        f"{[os.path.basename(f) for f in files]}"
    )

    blobs_dir = os.path.dirname(output_final_jsonl)
    generated_jsonls = []

    for file_path in files:
        jsonl_path = process_single_file(file_path, blobs_dir)
        if jsonl_path:
            generated_jsonls.append(jsonl_path)

    if generated_jsonls:
        concatenate_jsonls(generated_jsonls, output_final_jsonl)
        # Chama a análise após gerar o arquivo final
        analyze_jsonl_stats(output_final_jsonl)
    else:
        logger.warning("Nenhum JSONL foi gerado com sucesso.")


# --- UPLOAD ---


def upload_jsonl(config: PipelineConfig, local_file: str):
    """Faz o upload do arquivo JSONL agregado para o Azure Blob Storage."""
    logger.info("--- FASE 2: Upload para Azure Blob ---")
    blob_service = BlobServiceClient.from_connection_string(
        config.storage_conn_str
    )

    try:
        container = blob_service.create_container(config.blob_container_name)
        logger.info(f"Container '{config.blob_container_name}' criado.")
    except Exception:
        container = blob_service.get_container_client(
            config.blob_container_name
        )
        logger.info(f"Container '{config.blob_container_name}' existe.")

    blob_client = container.get_blob_client(config.jsonl_filename)
    with open(local_file, "rb") as data:
        blob_client.upload_blob(data, overwrite=True)

    logger.info(f"Arquivo {config.jsonl_filename} enviado.")


# --- AZURE SEARCH SETUP ---


def create_index(client: SearchIndexClient, config: PipelineConfig):
    """Cria ou atualiza o índice de busca."""
    logger.info(f"Criando Índice: {config.index_name}...")

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(
            name="content",
            type=SearchFieldDataType.String,
            analyzer_name="pt.microsoft",
        ),
        SearchableField(
            name="semantic_title",
            type=SearchFieldDataType.String,
            analyzer_name="pt.microsoft",
        ),
        SimpleField(
            name="in_id",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),
        SimpleField(
            name="manager", type=SearchFieldDataType.String, filterable=True
        ),
        SimpleField(name="url", type=SearchFieldDataType.String),
        SimpleField(
            name="type", type=SearchFieldDataType.String, filterable=True
        ),
        SimpleField(name="last_update", type=SearchFieldDataType.String),
        SimpleField(name="source_file", type=SearchFieldDataType.String),
        SimpleField(name="metadata", type=SearchFieldDataType.String),
        SearchField(
            name="embeddings",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            vector_search_dimensions=config.embedding_dimensions,
            vector_search_profile_name=config.vector_profile_name,
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name=config.hnsw_config_name)],
        profiles=[
            VectorSearchProfile(
                name=config.vector_profile_name,
                algorithm_configuration_name=config.hnsw_config_name,
            )
        ],
    )

    semantic_config = SemanticConfiguration(
        name=config.semantic_config_name,
        prioritized_fields=SemanticPrioritizedFields(
            title_field=SemanticField(field_name="semantic_title"),
            content_fields=[SemanticField(field_name="content")],
            keywords_fields=[SemanticField(field_name="in_id")],
        ),
    )

    index = SearchIndex(
        name=config.index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=SemanticSearch(configurations=[semantic_config]),
    )
    client.create_or_update_index(index)
    logger.info("Índice configurado.")


def create_datasource(client: SearchIndexerClient, config: PipelineConfig):
    """Configura a conexão com o Blob Storage."""
    logger.info("Configurando Data Source...")
    ds = SearchIndexerDataSourceConnection(
        name=config.datasource_name,
        type=SearchIndexerDataSourceType.AZURE_BLOB,
        connection_string=config.storage_conn_str,
        container=SearchIndexerDataContainer(name=config.blob_container_name),
    )
    client.create_or_update_data_source_connection(ds)


def create_skillset(client: SearchIndexerClient, config: PipelineConfig):
    """Configura o skillset de embeddings."""
    logger.info("Configurando Skillset...")
    embedding_skill = AzureOpenAIEmbeddingSkill(
        name="server-side-embedding",
        context="/document",
        resource_uri=config.openai_endpoint,
        deployment_id=config.embedding_deployment,
        api_key=config.openai_key,
        inputs=[
            InputFieldMappingEntry(name="text", source="/document/content")
        ],
        outputs=[
            OutputFieldMappingEntry(name="embedding", target_name="embeddings")
        ],
    )

    skillset = SearchIndexerSkillset(
        name=config.skillset_name,
        skills=[embedding_skill],
        description="Skillset docling embeddings",
    )
    client.create_or_update_skillset(skillset)


def create_indexer(client: SearchIndexerClient, config: PipelineConfig):
    """Configura o Indexer."""
    logger.info("Configurando Indexer...")
    indexer = SearchIndexer(
        name=config.indexer_name,
        data_source_name=config.datasource_name,
        target_index_name=config.index_name,
        skillset_name=config.skillset_name,
        parameters={
            "configuration": {
                "parsingMode": "jsonLines",
                "firstLineContainsHeaders": False,
            }
        },
        field_mappings=[
            FieldMapping(source_field_name="id", target_field_name="id"),
            FieldMapping(
                source_field_name="semantic_title",
                target_field_name="semantic_title",
            ),
            FieldMapping(
                source_field_name="content", target_field_name="content"
            ),
            FieldMapping(source_field_name="in_id", target_field_name="in_id"),
            FieldMapping(
                source_field_name="manager", target_field_name="manager"
            ),
            FieldMapping(source_field_name="url", target_field_name="url"),
            FieldMapping(source_field_name="type", target_field_name="type"),
            FieldMapping(
                source_field_name="last_update",
                target_field_name="last_update",
            ),
            FieldMapping(
                source_field_name="source_file",
                target_field_name="source_file",
            ),
            FieldMapping(
                source_field_name="metadata", target_field_name="metadata"
            ),
        ],
        output_field_mappings=[
            FieldMapping(
                source_field_name="/document/embeddings",
                target_field_name="embeddings",
            )
        ],
    )
    client.create_or_update_indexer(indexer)
    logger.info("Indexer configurado.")


def setup_search_infra(config: PipelineConfig):
    """Orquestra a configuração da infraestrutura de busca."""
    logger.info("--- FASE 3: Configurando Azure AI Search ---")

    index_client = SearchIndexClient(
        config.search_endpoint, AzureKeyCredential(config.search_key)
    )
    indexer_client = SearchIndexerClient(
        config.search_endpoint, AzureKeyCredential(config.search_key)
    )

    create_index(index_client, config)
    create_datasource(indexer_client, config)
    create_skillset(indexer_client, config)
    create_indexer(indexer_client, config)

    logger.info("--- FASE 4: Execução ---")
    logger.info("Disparando Indexer...")
    indexer_client.run_indexer(config.indexer_name)
    logger.info("Indexer disparado! Verifique no portal Azure.")


# --- MAIN ---


def main():
    try:
        config = PipelineConfig.from_env()
    except ValueError as e:
        logger.error(f"Erro de Configuração: {e}")
        exit(1)

    base_dir = os.getcwd()
    docs_dir = os.path.join(base_dir, "docs")
    blobs_dir = os.path.join(base_dir, "blobs")

    if not os.path.exists(docs_dir):
        logger.error(f"Diretório {docs_dir} não encontrado.")
        exit(1)

    os.makedirs(blobs_dir, exist_ok=True)

    jsonl_path = os.path.join(blobs_dir, config.jsonl_filename)

    try:
        process_documents(docs_dir, jsonl_path)

        if os.path.exists(jsonl_path):
            upload_jsonl(config, jsonl_path)
        else:
            logger.warning("Upload ignorado (arquivo não gerado).")

        setup_search_infra(config)
        logger.info("=== PROCESSO FINALIZADO COM SUCESSO ===")

    except Exception as e:
        logger.error(f"Erro fatal durante a execução: {e}")
        raise


if __name__ == "__main__":
    main()
