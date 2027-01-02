
from langchain_huggingface import HuggingFaceEmbeddings

def hugging_face_model():
    model = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

    return model