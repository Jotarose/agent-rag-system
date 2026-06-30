from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


class RAGSystem:
    def __init__(self, api_key: str, docs_dir: str = "documents"):
        self.api_key = api_key
        self.docs_dir = Path(docs_dir)
        self.vector_store = self._init_vector_store()

    def _init_vector_store(self):
        try:
            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small", api_key=self.api_key
            )
            return InMemoryVectorStore(embeddings)

        except ValueError as e:
            print(f"Error: API KEY not found - {str(e)}")

    def initialize_system(self):
        """Load and process (chunk, embbed and store) the documents"""
        loader = DirectoryLoader(
            path=self.docs_dir,
            glob="**/*.md",
            loader_cls=TextLoader,
        )
        docs = loader.load()

        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
        ]
        md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        for doc in docs:
            md_docs = md_splitter.split_text(doc.page_content)
            final_chunks = text_splitter.split_documents(md_docs)
            self.vector_store.add_documents(documents=final_chunks)

    def get_retriever(self) -> VectorStoreRetriever:
        if not self.vector_store:
            raise ValueError("Error: Vector Store not initialized.")
        return self.vector_store.as_retriever(search_kwargs={"k": 3})
