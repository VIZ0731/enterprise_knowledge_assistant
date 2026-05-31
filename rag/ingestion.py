# rag/ingestion.py
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter   # 改这里
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def build_vectorstore(docs_dir="data", persist_dir="vectorstore"):
    # 1. 加载文档
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")

    # 2. 文档分块 (Chunking)
    # 块大小 (chunk_size): 500 token，块重叠 (chunk_overlap): 100 token
    # 理由: 500 token 足够包含一个完整的语义单元，重叠部分能防止关键信息被生硬切断。
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]  # 优先按段落、行分割
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # 3. 生成嵌入并存入向量库
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(persist_dir)
    print(f"Vectorstore saved to {persist_dir}")

if __name__ == "__main__":
    build_vectorstore()