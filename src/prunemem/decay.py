"""EbbinghausDecay — implements forgetting curves for agent memory."""

import math
import time

from .models import DECAY_RATE, DECAY_HALF_LIFE, REACTIVATION_BOOST


class EbbinghausDecay:
    """Applies Ebbinghaus forgetting curve to memory relevance scores.
    
    The key insight: memories should decay exponentially when unused,
    but get a permanent boost each time they're recalled. This mirrors
    how human memory works — things you revisit become harder to forget.
    
    Formula:
        relevance = importance * (0.5 ^ (age_since_last_recall / half_life))
                  * (1 + recall_count * 0.1)
    
    Where:
    - half_life: how many days until relevance halves (default: 3)
    - recall_count: number of times memory was recalled (strengthens it)
    - importance: initial salience (0.0 to 1.0)
    """

    def __init__(self, half_life_days: float = DECAY_HALF_LIFE,
                 base_rate: float = DECAY_RATE):
        self.half_life = half_life_days
        self.base_rate = base_rate

    def apply(self, current_relevance: float, age_days: float,
              recall_count: int = 0, last_recalled: float = 0.0,
              importance: float = 0.5) -> float:
        """Calculate new relevance after decay.
        
        Args:
            current_relevance: previous relevance score
            age_days: age of memory in days
            recall_count: how many times recalled
            last_recalled: timestamp of last recall (epoch)
            importance: initial importance score
            
        Returns:
            New relevance (0.0 to 1.0)
        """
        # Time since last recall (or creation if never recalled)
        if last_recalled > 0:
            time_decay = (time.time() - last_recalled) / 86400.0
        else:
            time_decay = age_days
        
        if time_decay <= 0:
            return current_relevance
        
        # Ebbinghaus curve: exponential decay
        # R = R0 * 0.5^(t / half_life)
        decay_factor = 0.5 ** (time_decay / self.half_life)
        
        # Recall reinforcement: each recall makes the memory more resistant
        # to future decay (like myelin sheaths in the brain)
        reinforcement = 1.0 + (recall_count * 0.15)
        # Cap reinforcement at 3x (diminishing returns)
        reinforcement = min(reinforcement, 3.0)
        
        # Base importance as floor
        base = max(importance * 0.3, 0.01)
        
        # Compute new relevance
        new_relevance = base + (current_relevance - base) * decay_factor * reinforcement
        
        # Normalize to 0-1 range
        return max(0.0, min(1.0, new_relevance))

    def time_to_decay(self, importance: float = 0.5,
                      recall_count: int = 0) -> float:
        """Estimate how many days until a memory decays below threshold."""
        from .memory import DECAY_THRESHOLD
        
        if importance <= DECAY_THRESHOLD:
            return 0.0
        
        # Solve: importance * 0.5^(t/half_life) * (1 + recall*0.15) = threshold
        # t = half_life * log2(importance * reinforcement / threshold)
        reinforcement = min(1.0 + recall_count * 0.15, 3.0)
        effective = importance * reinforcement
        
        if effective <= DECAY_THRESHOLD:
            return 0.0
        
        t = self.half_life * math.log2(effective / DECAY_THRESHOLD)
        return max(0.0, t)

    def should_recall(self, current_relevance: float,
                      query_relevance: float) -> bool:
        """Heuristic: should we recall this memory given a query?
        
        Recalls a memory when the query is relevant enough to
        justify the reactivation cost.
        """
        return query_relevance > current_relevance * 0.5
