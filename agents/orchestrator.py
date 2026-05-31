# agents/orchestrator.py
from typing import List, Dict
import logging
import json
from agents.messages import AgentMessage, AgentRole, RetrievalRequest, SynthesisRequest
from agents.workers import RetrieverAgent, SynthesizerAgent, SafetyReviewerAgent
from safety.guardrails import apply_input_guardrails

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Orchestrator:
    def __init__(self, max_rounds: int = 3):
        self.retriever = RetrieverAgent()
        self.synthesizer = SynthesizerAgent()
        self.reviewer = SafetyReviewerAgent()
        self.max_rounds = max_rounds
        self.trace_log = []  # 完整追踪日志
    
    def process_query(self, user_query: str, user_role: str = "employee") -> str:
        self.trace_log = []
        
        # 阶段1: 输入护栏
        sanitized_query, blocked = apply_input_guardrails(user_query)
        if blocked:
            self._log(f"Input blocked: {sanitized_query}")
            return sanitized_query
        self._log(f"Input passed guardrails: {sanitized_query}")
        
        # 阶段2: 检索
        retrieval_msg = RetrievalRequest(query=sanitized_query)
        self._log(f"Orchestrator → Retriever: {retrieval_msg.query}")
        retrieval_result = self.retriever.process(retrieval_msg)
        self._log(f"Retriever → Orchestrator: {len(retrieval_result.chunks)} chunks")
        
        if not retrieval_result.chunks:
            return "I couldn't find any relevant information for your question."
        
        # 阶段3: 合成 (包含可能的反馈循环)
        synthesis_msg = SynthesisRequest(query=sanitized_query, chunks=retrieval_result.chunks)
        
        for round_num in range(1, self.max_rounds + 1):
            self._log(f"--- Synthesis Round {round_num} ---")
            
            # 合成草稿
            draft = self.synthesizer.process(synthesis_msg)
            self._log(f"Synthesizer → Orchestrator: Draft with {len(draft.cited_chunk_ids)} citations")
            
            # 安全审核
            verdict = self.reviewer.process(draft)
            self._log(f"Safety Reviewer → Orchestrator: Approved={verdict.approved}")
            
            if verdict.approved:
                self._log(f"Final answer approved.")
                self._save_trace()
                return verdict.final_response
            else:
                self._log(f"Safety feedback: {verdict.feedback}")
                # 如果未通过，将反馈发给Synthesizer重新生成
                synthesis_msg.feedback = verdict.feedback
        
        # 达到最大轮次仍未通过
        return "I'm unable to answer this question safely at this time."
    
    def _log(self, message: str):
        logger.info(message)
        self.trace_log.append(message)
    
    def _save_trace(self):
        """将追踪日志保存为JSONL文件"""
        with open("trace_log.jsonl", "a") as f:
            f.write(json.dumps({"trace": self.trace_log, "timestamp": str(__import__('datetime').datetime.now())}) + "\n")