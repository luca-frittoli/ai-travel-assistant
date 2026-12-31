import json
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from src.config import DEFAULT_EMBEDDING
from src.llamaindex_version.index import LLAMAINDEX_PATH, build_index

CHUNKS_PATH = "indexes/sections_max_len/chunks.json"


if __name__ == '__main__':
    with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    embed_model = FastEmbedEmbedding(model_name=DEFAULT_EMBEDDING)
    index = build_index(
        chunks=chunks,
        embed_model=embed_model,
        path=LLAMAINDEX_PATH
    )
    print(len(index.docstore.docs))