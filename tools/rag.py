from pathlib import Path
from tools.files import safe_path


def collection(chroma_dir):
    import chromadb
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection('documents')


def ingest(doc_root, chroma_dir, filename):
    path = safe_path(doc_root, filename, {'.txt', '.md'})
    text = path.read_text(encoding='utf-8')
    chunks = [text[i:i+900] for i in range(0, len(text), 750) if text[i:i+900].strip()]
    if not chunks:
        raise ValueError('Document is empty')
    coll = collection(chroma_dir)
    ids = [f'{path.name}#{i}' for i in range(len(chunks))]
    coll.upsert(ids=ids, documents=chunks, metadatas=[{'filename': path.name}] * len(chunks))
    return {'indexed': path.name, 'chunks': len(chunks)}


def search(chroma_dir, question):
    coll = collection(chroma_dir)
    if coll.count() == 0:
        return []
    res = coll.query(query_texts=[question], n_results=min(4, coll.count()), include=['documents', 'distances'])
    return [{'id': key, 'text': text, 'distance': dist} for key, text, dist in
            zip(res['ids'][0], res['documents'][0], res['distances'][0])]
