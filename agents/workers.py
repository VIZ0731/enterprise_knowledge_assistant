# agents/workers.py
from langchain_community.llms import Ollama
from rag.retrieval import HybridRetriever
from safety.guardrails import apply_output_guardrails
from agents.messages import RetrievalRequest, RetrievalResult, SynthesisRequest, SynthesisDraft, SafetyVerdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RetrieverAgent:
    def __init__(self):
        self.retriever = HybridRetriever()
    
    def process(self, msg: RetrievalRequest) -> RetrievalResult:
        logger.info(f"[Retriever] Searching for: {msg.query}")
        candidates = self.retriever.hybrid_search(msg.query, top_k=msg.top_k)
        reranked = self.retriever.rerank(msg.query, candidates, top_n=5)
        return RetrievalResult(query=msg.query, chunks=reranked)

class SynthesizerAgent:
    def __init__(self, model_name: str = "llama3.1:8b"):
        self.llm = Ollama(model=model_name, temperature=0.3)
    
    def process(self, msg: SynthesisRequest) -> SynthesisDraft:
        # 构建包含文档片段的提示
        context = "\n---\n".join([
            f"[Chunk ID: {c['chunk'].metadata.get('chunk_id', 'unknown')}]\n{c['chunk'].page_content}"
            for c in msg.chunks
        ])
        
        prompt = f"""You are a precise enterprise knowledge assistant. Answer the question using ONLY the information from the provided chunks. Every claim must cite its source chunk ID in brackets like this [chunk_123].

- If the answer cannot be found in the chunks, explicitly state: "I don't have enough information about [topic]."
- Do not use any external knowledge.
- Cite all sources used.

CONTEXT CHUNKS:
{context}

QUESTION: {msg.query}

ANSWER (with citations):"""
        
        response = self.llm.invoke(prompt)
        # 从回复中提取引用ID
        cited_ids = [c['chunk'].metadata.get('chunk_id', '') for c in msg.chunks]
        return SynthesisDraft(response=response, cited_chunk_ids=cited_ids)

class SafetyReviewerAgent:
    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.review_llm = Ollama(model=model_name, temperature=0)
    
    def process(self, draft: SynthesisDraft) -> SafetyVerdict:
        output, needs_regenerate = apply_output_guardrails(draft.response, draft.cited_chunk_ids)
        if needs_regenerate:
            return SafetyVerdict(approved=False, redacted=False, feedback=output, final_response="")
        return SafetyVerdict(approved=True, redacted=False, feedback=None, final_response=output)