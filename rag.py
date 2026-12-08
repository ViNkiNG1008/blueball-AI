from io import BytesIO

from fastembed import TextEmbedding
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4
MAX_FILE_MB = 10
MAX_CHUNKS = 2000  # caps memory and indexing time per session
SUPPORTED_TYPES = ["pdf", "txt", "md"]


class FastEmbedEmbeddings(Embeddings):
    """
    Small LangChain wrapper around fastembed. fastembed runs an ONNX
    model on the CPU, so there's no PyTorch download - that keeps the
    app inside Streamlit Cloud's memory limit. Create it once per
    server (app.py caches it) because loading the model takes a while.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def load_file(name: str, data: bytes) -> list[Document]:
    """
    Turns one uploaded file into Documents: one per page for a PDF,
    one for the whole file for .txt / .md. Each keeps its file name
    (and page number) so answers can cite where they came from.
    """
    extension = name.rsplit(".", 1)[-1].lower()
    if extension == "pdf":
        reader = PdfReader(BytesIO(data))
        return [
            Document(
                page_content=text,
                metadata={"source": name, "page": number},
            )
            for number, page in enumerate(reader.pages, start=1)
            if (text := (page.extract_text() or "").strip())
        ]
    if extension in ("txt", "md"):
        text = data.decode("utf-8", errors="replace").strip()
        return [Document(page_content=text, metadata={"source": name})] if text else []
    raise ValueError(f"Unsupported file type: {name}")


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """
    Embeds the chunks into a FAISS index held in memory. It lives only
    in the visitor's session - nothing is written to disk or shared
    between visitors. The embeddings are normalized, so inner-product
    search ranks passages by cosine similarity.
    """
    return FAISS.from_documents(
        chunks,
        embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


def index_files(files: list[tuple[str, bytes]], embeddings: Embeddings) -> tuple:
    """
    Reads, chunks and embeds uploaded files, given as (name, bytes)
    pairs. Used by both the Streamlit app and the REST API. Returns the
    vector store (None if nothing could be read), the names that were
    indexed, and warnings about files that were skipped.
    """
    chunks, names, warnings = [], [], []
    for name, data in files:
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            warnings.append(f"{name} is over {MAX_FILE_MB} MB and was skipped.")
            continue
        try:
            documents = load_file(name, data)
        except Exception as error:
            warnings.append(f"Couldn't read {name}: {error}")
            continue
        if not documents:
            warnings.append(
                f"No text found in {name} (a scanned PDF has no text to read)."
            )
            continue
        chunks.extend(split_documents(documents))
        names.append(name)

    if len(chunks) > MAX_CHUNKS:
        warnings.append(
            f"The documents are long, so only the first {MAX_CHUNKS} "
            "passages were indexed."
        )
        chunks = chunks[:MAX_CHUNKS]

    store = build_vector_store(chunks, embeddings) if chunks else None
    return store, names, warnings


def format_source(metadata: dict) -> str:
    page = metadata.get("page")
    source = metadata.get("source", "unknown")
    return f"{source}, page {page}" if page else source


def make_document_search_tool(store: FAISS):
    """
    Returns the 'search_documents' tool bound to this session's store.
    It's handed to 'solve' next to Tavily, so the model decides when a
    question needs the uploaded documents.
    """

    @tool
    def search_documents(query: str) -> str:
        """Search the documents the user uploaded and return the most
        relevant passages, each labelled with its file name and page.
        Use this for any question that could be answered from those
        documents."""
        results = store.similarity_search(query, k=TOP_K)
        if not results:
            return "No relevant passages found in the uploaded documents."
        return "\n\n---\n\n".join(
            f"[{format_source(doc.metadata)}]\n{doc.page_content}"
            for doc in results
        )

    return search_documents
