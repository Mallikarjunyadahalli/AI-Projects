
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

def load_documents():
    # loader = PyPDFLoader(file_path=file_path)
    loader = DirectoryLoader(
        "data/",
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    
    documents = loader.load()

    return documents