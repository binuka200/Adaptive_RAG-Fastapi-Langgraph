from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from langchain_community.vectorstores import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_mistralai import MistralAIEmbeddings
import os

load_dotenv()


class Ingester():
    # Supported file extensions
    SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".doc", ".pptx", ".ppt",
                            ".txt", ".html", ".htm", ".md", ".rtf", ".odt", ".xlsx", ".xls"]

    def __init__(self):
        self.embedding_function = MistralAIEmbeddings()
        self.vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=self.embedding_function
        )

    def load_documents(self, file_path: str):
        """
        Load a single document from the specified file path.

        Args:
            file_path (str): Path to the document file to load

        Returns:
            List: List of loaded documents

        Raises:
            ValueError: If file extension is not supported or file doesn't exist
        """
        # Check if file exists
        if not os.path.exists(file_path):
            raise ValueError(f"File does not exist: {file_path}")

        # Check file extension
        file_extension = os.path.splitext(file_path)[1].lower()
        if file_extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {file_extension}. Supported types: {', '.join(self.SUPPORTED_EXTENSIONS)}")

        try:
            loader = UnstructuredLoader(file_path)
            docs = loader.load()
            print(f"Successfully loaded: {file_path}")

            # Filter complex metadata to avoid ChromaDB validation errors
            docs = filter_complex_metadata(docs)

            return docs
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            raise

    def split_documents(self, docs_list):
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=1000, chunk_overlap=200
        )
        doc_splits = text_splitter.split_documents(docs_list)
        return doc_splits

    def add_to_vectorstore(self, doc_splits):
        self.vectorstore = Chroma.from_documents(
            documents=doc_splits,
            embedding=self.embedding_function,
            persist_directory="./chroma_db"
        )
        return self.vectorstore
