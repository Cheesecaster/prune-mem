"""Core data structures for prunemem."""

import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

# Decay curve parameters (Ebbinghaus-inspired)
# These control how fast memories fade if not recalled
DECAY_RATE = 0.5          # base decay rate per day
DECAY_HALF_LIFE = 3.0     # days until relevance halves
REACTIVATION_BOOST = 1.5  # multiplier when a decayed memory is recalled

@dataclass
class Memory:
    """A raw memory entry — what the agent logs from an interaction."""
    content: str
    category: str = "general"       # e.g. "debugging", "preference", "architecture"
    importance: float = 0.5         # 0.0 to 1.0, initial salience
    created_at: float = field(default_factory=time.time)
    recall_count: int = 0
    last_recalled: float = 0.0
    tags: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    @property
    def age_days(self) -> float:
        return (time.time() - self.created_at) / 86400.0

    def recall(self):
        """Mark this memory as recalled (strengthens it)."""
        self.recall_count += 1
        self.last_recalled = time.time()
        # Boost importance based on recall frequency
        boost = min(self.recall_count * 0.1, 0.4)
        self.importance = min(1.0, self.importance + boost)

@dataclass 
class MemoryState:
    """A memory after passing through the Decay Engine.
    Tracks both the raw data and its current cognitive state."""
    memory: Memory
    relevance: float = 1.0          # current activation level (0.0 to 1.0)
    is_decay: bool = False          # true if relevance fallen below threshold
    compressed_to: Optional[str] = None  # distilled instinct text (if compressed)

    @property
    def effective_weight(self) -> float:
        """Weight used during context retrieval."""
        if self.is_decay:
            return self.relevance * 0.2  # decayed memories get 80% discount
        return self.relevance

    def reactivate(self):
        """Recall a decayed memory — it returns stronger (reactivation boost)."""
        if self.is_decay:
            self.relevance = min(1.0, self.relevance * REACTIVATION_BOOST)
            self.is_decay = False
            self.memory.recall()

@dataclass
class Instinct:
    """A compressed, high-signal summary derived from multiple raw memories.
    This is what gets injected into agent context — dense, actionable, low-token."""
    text: str
    source_count: int           # how many raw memories were compressed
    categories: list[str]       # merged categories from sources
    confidence: float = 1.0     # how reliable this distillation is
    created_at: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    @property
    def token_estimate(self) -> int:
        """Rough token count (avg 4 chars per token)."""
        return max(1, len(self.text) // 4)

@dataclass
class Lease:
    """A memory lease — temporary injection of another agent's compressed knowledge."""
    module_id: str
    leased_from: str            # agent ID who owns the module
    leased_to: str              # agent ID who borrowed
    instincts: list[Instinct]
    expires_at: float
    started_at: float = field(default_factory=time.time)

    @property
    def is_active(self) -> bool:
        return time.time() < self.expires_at

    @property
    def remaining_hours(self) -> float:
        remaining = (self.expires_at - time.time()) / 3600
        return max(0.0, remaining)
