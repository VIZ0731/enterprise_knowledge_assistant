# agents/messages.py
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum
import uuid

class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    RETRIEVER = "retriever"
    SYNTHESIZER = "synthesizer"
    SAFETY_REVIEWER = "safety_reviewer"

# --- A2A风格的消息信封 ---
class AgentMessage(BaseModel):
    sender: AgentRole
    recipient: AgentRole
    correlation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    payload: Dict[str, Any]

# --- 具体的消息类型 ---
class RetrievalRequest(BaseModel):
    query: str
    top_k: int = 20

class RetrievalResult(BaseModel):
    query: str
    chunks: List[Dict]  # [{chunk_id, content, score, metadata}]

class SynthesisRequest(BaseModel):
    query: str
    chunks: List[Dict]
    user_role: str = "employee"

class SynthesisDraft(BaseModel):
    response: str
    cited_chunk_ids: List[str]

class SafetyVerdict(BaseModel):
    approved: bool
    redacted: bool
    feedback: Optional[str]
    final_response: str