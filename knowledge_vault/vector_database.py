from langchain_community.vectorstores import FAISS
from embedding_model import hugging_face_model
from splitter import text_splitter

def vector_db(document, embedding_model):
    vector = FAISS.from_documents(
        documents=document,
        embedding=embedding_model
    )
    
    return vector