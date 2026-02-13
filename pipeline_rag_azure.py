import os
import json
import logging
import tiktoken
import glob
import ast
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
    SearchIndexerDataType,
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

# --- CARREGAR VARIÁVEIS DE AMBIENTE (.env) ---
# Se não usar .env, preencha as strings abaixo manualmente
load_dotenv()

# Configurações do Azure AI Search
# Configurações do Azure AI Search
SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME")
INDEXER_NAME = os.getenv("AZURE_SEARCH_INDEXER_NAME")
DATASOURCE_NAME = os.getenv("AZURE_SEARCH_DATASOURCE_NAME")
SKILLSET_NAME = os.getenv("AZURE_SEARCH_SKILLSET_NAME")
SEMANTIC_CONFIG_NAME = os.getenv("AZURE_SEARCH_SEMANTIC_CONFIG")
VECTOR_PROFILE_NAME = os.getenv("AZURE_SEARCH_VECTOR_PROFILE")
HNSW_CONFIG_NAME = os.getenv("AZURE_SEARCH_HNSW_CONFIG")

# Configurações do Azure Storage (Blob)
STORAGE_CONN_STR = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
BLOB_CONTAINER_NAME = os.getenv("AZURE_STORAGE_CONTAINER_NAME")
JSONL_FILENAME = os.getenv("JSONL_FILENAME")

# Configurações do Azure OpenAI (Para o Skillset gerar embeddings)
OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
EMBEDDING_DEPLOYMENT = (
    "text-embedding-3-small"  # Nome do deployment no Azure AI Studio
)
EMBEDDING_DIMENSIONS = 1536  # 1536 para ada-002 e 3-small

# --- FUNÇÕES AUXILIARES ---


def get_openai_token_len(text: str) -> int:
    """Calcula tokens usando o encoding cl100k_base (GPT-4/Embeddings)."""
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def sanitize_id(text_id: str) -> str:
    """Azure Search IDs só aceitam letras, números, traços e underscores."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text_id)


def get_metadata_for_file(file_path: str) -> dict:
    """
    Lê o arquivo de metadados sidecar.
    (ex: documento.pdf -> documento.metadata).
    Espera um dicionário Python válido (ex: {'key': 'value'}).
    """
    base_path, _ = os.path.splitext(file_path)
    metadata_path = f"{base_path}.metadata"

    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                content = f.read()
                # ast.literal_eval é seguro para avaliar strings com literais
                return ast.literal_eval(content)
        except Exception as e:
            logger.warning(f"Erro ao ler metadata de {file_path}: {e}")
            return {}
    else:
        logger.warning(f"Metadata não encontrado para: {file_path}")
        return {}


def process_documents_in_directory(input_dir: str, output_final_jsonl: str):
    logger.info(f"--- FASE 1: Processando documentos em {input_dir} ---")

    # Encontrar arquivos .txt e .pdf
    files = glob.glob(os.path.join(input_dir, "*.txt")) + glob.glob(
        os.path.join(input_dir, "*.pdf")
    )

    if not files:
        logger.warning(
            f"Nenhum arquivo .txt ou .pdf encontrado em {input_dir}"
        )
        return

    logger.info(f"Encontrados {len(files)} arquivos para processar.")

    # Diretório de blobs (assumindo que output_final_jsonl está em blobs/)
    blobs_dir = os.path.dirname(output_final_jsonl)

    # 1. Processar cada arquivo e gerar um JSONL individual
    individual_jsonls = []

    for file_path in files:
        try:
            filename = os.path.basename(file_path)
            logger.info(f"Processando: {filename}")

            # Carregar Metadata
            metadata = get_metadata_for_file(file_path)

            # Garante que temos um in_id, senão usa o nome do arquivo
            if "in_id" not in metadata:
                metadata["in_id"] = os.path.splitext(filename)[0]

            # Nome do arquivo JSONL individual
            individual_jsonl_name = f"{metadata['in_id']}.jsonl"
            individual_jsonl_path = os.path.join(
                blobs_dir, individual_jsonl_name
            )

            # Converter Documento
            converter = DocumentConverter()
            result = converter.convert(file_path)
            doc = result.document

            # Hybrid Chunking
            chunker = HybridChunker(
                tokenizer_func=get_openai_token_len,
                max_tokens=1024,  # Tamanho ideal para RAG
                merge_peers=True,
            )
            chunks = list(chunker.chunk(doc))
            logger.info(f"  -> Gerados {len(chunks)} chunks.")

            # Escrever Chunks no JSONL Individual
            with open(individual_jsonl_path, "w", encoding="utf-8") as f_ind:
                for i, chunk in enumerate(chunks):
                    # Criar um ID único e seguro para o Azure
                    safe_id = sanitize_id(f"{metadata['in_id']}_chunk_{i}")

                    hierarchy = (
                        " > ".join(chunk.meta.headings)
                        if chunk.meta.headings
                        else "Geral"
                    )
                    semantic_title = f"{metadata['in_id']} - {hierarchy}"

                    entry = {
                        "id": safe_id,
                        # --- Para o Ranker (Busca) ---
                        "content": chunk.text,
                        "semantic_title": semantic_title,
                        # --- Para o LLM (Citação) e Filtros ---
                        "in_id": metadata.get("in_id", ""),
                        "manager": metadata.get("manager", ""),
                        "url": metadata.get("url", ""),
                        "type": metadata.get("type", ""),
                        "last_update": metadata.get("last_update", ""),
                        "source_file": filename,
                        # Campo metadata deve ser uma STRING JSON válida
                        "metadata": json.dumps(
                            chunk.meta.export_json_dict(), ensure_ascii=False
                        ),
                    }
                    f_ind.write(json.dumps(entry, ensure_ascii=False) + "\n")

            individual_jsonls.append(individual_jsonl_path)
            logger.info(f"  -> Salvo em {individual_jsonl_name}")

        except Exception as e:
            logger.error(f"Erro ao processar arquivo {file_path}: {e}")
            continue

    # 2. Concatenar todos os JSONLs no arquivo final
    logger.info("--- FASE 1.5: Concatenando arquivos JSONL ---")
    with open(output_final_jsonl, "w", encoding="utf-8") as f_final:
        for jsonl_path in individual_jsonls:
            with open(jsonl_path, "r", encoding="utf-8") as f_ind:
                for line in f_ind:
                    f_final.write(line)

    logger.info(
        f"Processamento concluído. Arquivo Final: {output_final_jsonl}"
    )


# --- 2. AZURE BLOB: UPLOAD ---


def upload_to_blob(local_file: str):
    logger.info("--- FASE 2: Upload para Azure Blob ---")
    blob_service = BlobServiceClient.from_connection_string(STORAGE_CONN_STR)

    # Criar container se não existir
    try:
        container_client = blob_service.create_container(BLOB_CONTAINER_NAME)
        logger.info(f"Container '{BLOB_CONTAINER_NAME}' criado.")
    except Exception:
        container_client = blob_service.get_container_client(
            BLOB_CONTAINER_NAME
        )
        logger.info(f"Container '{BLOB_CONTAINER_NAME}' já existe.")

    # Upload
    blob_client = container_client.get_blob_client(JSONL_FILENAME)
    with open(local_file, "rb") as data:
        blob_client.upload_blob(data, overwrite=True)
    logger.info(f"Arquivo {JSONL_FILENAME} enviado para a nuvem.")


# --- 3. AZURE SEARCH: CRIAÇÃO DA INFRAESTRUTURA ---


def setup_azure_search():
    logger.info("--- FASE 3: Configurando Azure AI Search ---")

    # Clientes
    index_client = SearchIndexClient(
        SEARCH_ENDPOINT, AzureKeyCredential(SEARCH_KEY)
    )
    indexer_client = SearchIndexerClient(
        SEARCH_ENDPOINT, AzureKeyCredential(SEARCH_KEY)
    )

    # A. Criar o ÍNDICE (Com Busca Semântica e Vetorial)
    logger.info(f"Criando/Atualizando Índice: {INDEX_NAME}...")

    # Definição dos campos
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        # Campos Principais de Busca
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
        # Campos de Metadados (Retrievable=True por padrão)
        # Filterable=True permite que você faça: $filter=law_name eq 'Lei 8112'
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
        # Campo Vetorial
        SearchField(
            name="embeddings",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name=VECTOR_PROFILE_NAME,
        ),
    ]
    # Configuração Vetorial (HNSW)
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name=HNSW_CONFIG_NAME)],
        profiles=[
            VectorSearchProfile(
                name=VECTOR_PROFILE_NAME,
                algorithm_configuration_name=HNSW_CONFIG_NAME,
            )
        ],
    )

    # Configuração Semântica (Semantic Ranker)
    semantic_config = SemanticConfiguration(
        name=SEMANTIC_CONFIG_NAME,
        prioritized_fields=SemanticPrioritizedFields(
            # O Ranker vai focar MUITO aqui para entender o tópico
            title_field=SemanticField(field_name="semantic_title"),
            # E aqui para ver se a resposta está no texto
            content_fields=[SemanticField(field_name="content")],
            # O nome da lei ajuda como palavra-chave de desempate
            keywords_fields=[SemanticField(field_name="in_id")],
        ),
    )
    semantic_search = SemanticSearch(configurations=[semantic_config])

    # Montagem do Índice
    index = SearchIndex(
        name=INDEX_NAME,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
    )
    index_client.create_or_update_index(index)
    logger.info("Índice configurado.")

    # B. Criar DATA SOURCE (Blob)
    logger.info("Configurando Data Source...")
    ds = SearchIndexerDataSourceConnection(
        name=DATASOURCE_NAME,
        type=SearchIndexerDataType.AZURE_BLOB,
        connection_string=STORAGE_CONN_STR,
        container=SearchIndexerDataContainer(name=BLOB_CONTAINER_NAME),
    )
    indexer_client.create_or_update_data_source_connection(ds)

    # C. Criar SKILLSET (Geração de Embeddings Server-Side)
    logger.info("Configurando Skillset (Azure OpenAI)...")
    embedding_skill = AzureOpenAIEmbeddingSkill(
        name="server-side-embedding",
        context="/document",  # Executa uma vez por linha do JSONL
        resource_uri=OPENAI_ENDPOINT,
        deployment_id=EMBEDDING_DEPLOYMENT,
        api_key=OPENAI_KEY,
        inputs=[
            # Pega o texto do campo 'content' do JSONL
            InputFieldMappingEntry(name="text", source="/document/content")
        ],
        outputs=[
            # Salva o vetor numa variável temporária 'embeddings'
            OutputFieldMappingEntry(name="embedding", target_name="embeddings")
        ],
    )

    skillset = SearchIndexerSkillset(
        name=SKILLSET_NAME,
        skills=[embedding_skill],
        description="Skillset para vetorizar chunks do Docling",
    )
    indexer_client.create_or_update_skillset(skillset)

    # D. Criar INDEXER (O Maestro)
    logger.info("Configurando Indexer...")
    indexer = SearchIndexer(
        name=INDEXER_NAME,
        data_source_name=DATASOURCE_NAME,
        target_index_name=INDEX_NAME,
        skillset_name=SKILLSET_NAME,
        # Configuração para ler JSONL
        parameters={
            "configuration": {
                "parsingMode": "jsonLines",
                "firstLineContainsHeaders": False,
            }
        },
        # Mapeamento 1: Do JSONL para o Índice (Campos diretos)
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
        # Mapeamento 2: Do Skillset (Memória) para o Índice (Vetor)
        output_field_mappings=[
            FieldMapping(
                source_field_name="/document/embeddings",  # Vem do Skillset
                target_field_name="embeddings",  # Vai para o campo SearchField
            )
        ],
    )
    indexer_client.create_or_update_indexer(indexer)
    logger.info("Indexer configurado.")

    # E. Executar
    logger.info("--- FASE 4: Execução ---")
    logger.info("Disparando Indexer...")
    indexer_client.run_indexer(INDEXER_NAME)

    logger.info("Indexer disparado! Verifique no portal Azure.")
    logger.info("Acesse: Portal Azure -> AI Search -> Indexers.")


# --- MAIN ---

if __name__ == "__main__":
    # Diretório Local contendo .txt/.pdf e .metadata
    DOCS_DIR = os.path.join(os.getcwd(), "docs")

    # Diretório Local para salvar os blobs JSONL
    BLOBS_DIR = os.path.join(os.getcwd(), "blobs")

    # Verifica se os diretórios existem
    if not os.path.exists(DOCS_DIR):
        logger.error(
            f"Diretório {DOCS_DIR} não encontrado."
            " Crie docs/ e adicione arquivos"
        )
        exit(1)

    if not os.path.exists(BLOBS_DIR):
        try:
            os.makedirs(BLOBS_DIR)
            logger.info(f"Diretório {BLOBS_DIR} criado com sucesso.")
        except Exception as e:
            logger.error(f"Erro ao criar diretório {BLOBS_DIR}: {e}")
            exit(1)

    # Caminho completo para o JSONL
    JSONL_PATH = os.path.join(BLOBS_DIR, JSONL_FILENAME)

    # Fluxo Completo
    try:
        # Passo 1: Processar pasta -> JSONL (caminho completo)
        process_documents_in_directory(DOCS_DIR, JSONL_PATH)

        # Passo 2: Upload JSONL -> Blob (passando caminho completo local)
        if os.path.exists(JSONL_PATH):
            upload_to_blob(JSONL_PATH)
        else:
            logger.warning(
                "Nenhum arquivo JSONL gerado. O upload será ignorado."
            )

        # Passo 3 & 4: Configurar e Rodar Azure Search (Indexer + Skillset)
        setup_azure_search()

        logger.info("=== PROCESSO FINALIZADO COM SUCESSO ===")

    except Exception as e:
        logger.error(f"Ocorreu um erro fatal: {e}")
        raise
