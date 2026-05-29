"""Distiller — compresses raw memories into high-density instincts."""

from typing import Optional

from .models import Memory, Instinct


class Distiller:
    """Compresses groups of raw memories into distilled instincts.
    
    Two modes:
    1. Heuristic (default): rule-based compression, zero dependencies
    2. LLM-assisted: uses an OpenAI-compatible client for richer compression
    """

    def __init__(self, llm_client=None, model: str = "gpt-4o-mini"):
        self.llm_client = llm_client
        self.model = model

    def compress(self, memories: list[Memory], category: str = "general",
                 max_tokens: int = 200) -> Optional[Instinct]:
        """Compress a group of memories into a single instinct."""
        if not memories:
            return None
        
        if self.llm_client:
            return self._llm_compress(memories, category, max_tokens)
        return self._heuristic_compress(memories, category)

    def _heuristic_compress(self, memories: list[Memory], category: str) -> Optional[Instinct]:
        """Rule-based compression: extract common patterns, merge content."""
        if len(memories) < 2:
            return None
        
        # Extract key phrases (words appearing in >50% of memories)
        word_counts: dict[str, int] = {}
        for mem in memories:
            words = set(mem.content.lower().split())
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
        
        threshold = len(memories) // 2
        key_words = [w for w, c in word_counts.items() if c >= threshold and len(w) > 3]
        key_words.sort(key=lambda w: word_counts[w], reverse=True)
        
        # Build instinct text
        parts = [f"[{category}]"]
        
        # Add key themes
        if key_words[:5]:
            parts.append("Themes: " + ", ".join(key_words[:5]))
        
        # Add summary of content length
        total_chars = sum(len(m.content) for m in memories)
        parts.append(f"Condensed from {len(memories)} entries ({total_chars} chars)")
        
        # Add most important memory as anchor
        best = max(memories, key=lambda m: m.importance)
        parts.append(f"Key insight: {best.content[:120]}")
        
        instinct_text = ". ".join(parts) + "."
        
        return Instinct(
            text=instinct_text,
            source_count=len(memories),
            categories=[category],
            confidence=0.7 if len(memories) >= 3 else 0.5,
        )

    def _llm_compress(self, memories: list[Memory], category: str,
                      max_tokens: int) -> Optional[Instinct]:
        """Use LLM to distill memories into a dense instinct summary."""
        if not self.llm_client or len(memories) < 2:
            return self._heuristic_compress(memories, category)
        
        # Build prompt
        entries = []
        for i, m in enumerate(memories, 1):
            entries.append(f"{i}. [{m.category}] {m.content}")
        
        prompt = (
            f"Compress these {len(memories)} agent memories into a single "
            f"high-density instinct statement (max {max_tokens} tokens).\n"
            f"Focus on actionable patterns and preferences.\n"
            f"Be concise — every word must earn its place.\n\n"
            f"Memories:\n" + "\n".join(entries) + "\n\n"
            f"Return ONLY the instinct text, nothing else."
        )
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.3,
            )
            text = response.choices[0].message.content.strip()
            
            return Instinct(
                text=text,
                source_count=len(memories),
                categories=[category],
                confidence=0.9,
            )
        except Exception:
            # Fallback to heuristic on LLM error
            return self._heuristic_compress(memories, category)
