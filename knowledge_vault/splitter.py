
from langchain_text_splitters import RecursiveCharacterTextSplitter

def text_splitter(documents: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    document = splitter.split_documents(documents=documents)

    return document