# test_retrieval.py
from rag.retrieval import HybridRetriever

retriever = HybridRetriever()
query = input("Enter your query: ")
results = retriever.hybrid_search(query, top_k=10)
print(f"Found {len(results)} candidates.")
reranked = retriever.rerank(query, results, top_n=3)
for i, res in enumerate(reranked):
    print(f"\nRank {i+1}: [{res['chunk'].metadata.get('source', '?')}]")
    print(res['chunk'].page_content[:200])