# rag/retrieval.py
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
import numpy as np
from typing import List, Dict

class HybridRetriever:
    def __init__(self, persist_dir="vectorstore"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = FAISS.load_local(
            persist_dir,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        # 获取所有分块
        self.chunks = list(self.vectorstore.docstore._dict.values())

        # 初始化 BM25 关键词检索器
        self.bm25 = BM25Okapi([c.page_content.split() for c in self.chunks])

    def hybrid_search(self, query: str, top_k: int = 20) -> List[Dict]:
        # Dense 检索 (语义)
        dense_results = self.vectorstore.similarity_search_with_score(query, k=top_k)

        # Sparse 检索 (关键词)
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        sparse_indices = np.argsort(bm25_scores)[::-1][:top_k]
        sparse_results = [(self.chunks[i], bm25_scores[i]) for i in sparse_indices]

        # 倒数排名融合 (RRF)
        rrf_scores = {}
        k = 60
        for rank, (doc, _) in enumerate(dense_results):
            doc_id = doc.metadata.get("source", id(doc))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        for rank, (doc, _) in enumerate(sparse_results):
            doc_id = doc.metadata.get("source", id(doc))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        doc_map = {doc.metadata.get("source", id(doc)): doc for doc in self.chunks}

        results = []
        for doc_id, score in sorted_docs[:top_k]:
            if doc_id in doc_map:
                results.append({"chunk": doc_map[doc_id], "score": score})
        return results

    def rerank(self, query: str, candidates: List[Dict], top_n: int = 5) -> List[Dict]:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder('BAAI/bge-reranker-base')

        pairs = [[query, c["chunk"].page_content] for c in candidates]
        scores = reranker.predict(pairs)

        for i, score in enumerate(scores):
            candidates[i]["rerank_score"] = float(score)
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_n]