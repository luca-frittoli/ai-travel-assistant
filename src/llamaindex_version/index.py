from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import BaseNode, TextNode

LLAMAINDEX_PATH = "indexes/llamaindex"


def chunk_to_node(chunk: dict) -> TextNode:
    metadata_keys = [key for key in chunk if key not in ["id", "text"]]
    return TextNode(
        id_=chunk["id"],
        text=chunk["text"],
        metadata={
            key: chunk[key] for key in metadata_keys
        },
        excluded_embed_metadata_keys=metadata_keys,
        excluded_llm_metadata_keys=metadata_keys
    )

def node_to_chunk(node: BaseNode) -> dict:
    return {
        "id": node.id_,
        "text": node.text,
        **node.metadata
    }

def build_index(chunks: list[dict], embed_model: BaseEmbedding, path: str) -> VectorStoreIndex:
    nodes = [chunk_to_node(chunk) for chunk in chunks]
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)
    index.storage_context.persist(persist_dir=path)
    return index

def load_index(chunks: list[dict], embed_model: BaseEmbedding, path: str) -> VectorStoreIndex:
    storage_context = StorageContext.from_defaults(persist_dir=path)
    index = load_index_from_storage(storage_context, embed_model=embed_model)
    index_chunks = [node_to_chunk(node) for node in index.docstore.docs.values()]
    if index_chunks != chunks:
        raise ValueError(
            "The LlamaIndex index doesn't match the chunks; "
            "rebuild it with `python -m scripts.build_llamaindex`."
        )

    return index

