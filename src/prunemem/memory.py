"""Mind — the core MemoryManager entry point for prune-mem."""

import json
import os
import time
from pathlib import Path
from typing import Optional

from .models import Memory, MemoryState, Instinct, Lease
from .distiller import Distiller
from .decay import EbbinghausDecay
from .lease import LeaseProtocol

DECAY_THRESHOLD = 0.15  # below this, memory is "decayed" (deprioritized, not deleted)

class Mind:
    """Unified cognitive interface for autonomous agents.
    
    Usage:
        mind = Mind()
        mind.remember("user prefers blue charts", category="preference")
        mind.remember("D3 scaleLinear works best", category="coding")
        
        instincts = mind.distill()           # compress raw -> instincts
        context = mind.retrieve("d3 chart")  # get active memories for query
        mind.lease("react-module", duration_hours=1)  # borrow expertise
    """

    def __init__(
        self,
        storage_path: str = "~/.prunemem",
        llm_client = None,          # optional: openai-compatible client for distillation
        llm_model: str = "gpt-4o-mini",
    ):
        self.storage = Path(os.path.expanduser(storage_path))
        self.storage.mkdir(parents=True, exist_ok=True)
        
        self._memories: dict[str, MemoryState] = {}
        self._instincts: list[Instinct] = []
        self._leases: list[Lease] = []
        self._distiller = Distiller(llm_client=llm_client, model=llm_model)
        self._decay = EbbinghausDecay()
        self._lease_proto = LeaseProtocol()
        
        self._load()

    # ── Core API ──────────────────────────────────────────────────────

    def remember(self, content: str, category: str = "general",
                 importance: float = 0.5, tags: list[str] | None = None) -> str:
        """Log a new memory. Returns memory ID."""
        mem = Memory(content=content, category=category,
                     importance=importance, tags=tags or [])
        state = MemoryState(memory=mem)
        self._memories[mem.id] = state
        self._save()
        return mem.id

    def recall(self, memory_id: str) -> bool:
        """Recall a memory by ID. Strengthens it (reactivation if decayed)."""
        state = self._memories.get(memory_id)
        if not state:
            return False
        state.reactivate() if state.is_decay else state.memory.recall()
        self._save()
        return True

    def forget(self, memory_id: str) -> bool:
        """Hard-delete a memory. Use sparingly — prefer decay over forgetting."""
        if memory_id in self._memories:
            del self._memories[memory_id]
            self._save()
            return True
        return False

    def retrieve(self, query: str, top_k: int = 5,
                 include_decayed: bool = False) -> list[MemoryState]:
        """Retrieve memories relevant to a query, ranked by effective weight."""
        states = list(self._memories.values())
        
        # Filter decayed unless explicitly requested
        if not include_decayed:
            states = [s for s in states if not s.is_decay]
        
        # Score by relevance + keyword overlap with query
        query_lower = query.lower()
        for s in states:
            content_lower = s.memory.content.lower()
            overlap = sum(1 for w in query_lower.split() if w in content_lower)
            category_match = 2.0 if s.memory.category.lower() in query_lower else 0.0
            tag_match = sum(1.0 for t in s.memory.tags if t.lower() in query_lower)
            s._query_score = s.effective_weight * (1 + overlap + category_match + tag_match)
        
        states.sort(key=lambda s: getattr(s, '_query_score', 0), reverse=True)
        return states[:top_k]

    # ── Distillation ──────────────────────────────────────────────────

    def distill(self, category: str | None = None,
                max_tokens: int = 200) -> list[Instinct]:
        """Compress raw memories into instincts.
        
        Groups memories by category, then compresses each group into
        a high-density instinct summary.
        """
        # Group by category
        groups: dict[str, list[MemoryState]] = {}
        for sid, state in self._memories.items():
            cat = state.memory.category
            if category and cat != category:
                continue
            groups.setdefault(cat, []).append(state)
        
        new_instincts = []
        for cat, states in groups.items():
            if len(states) < 2:
                continue  # can't distill a single memory
            memories = [s.memory for s in states]
            instinct = self._distiller.compress(memories, category=cat,
                                                 max_tokens=max_tokens)
            if instinct:
                new_instincts.append(instinct)
                # Mark source states as compressed
                for s in states:
                    s.compressed_to = instinct.id
        
        self._instincts.extend(new_instincts)
        self._save()
        return new_instincts

    def get_instincts(self, category: str | None = None) -> list[Instinct]:
        """Return all distilled instincts, optionally filtered."""
        if category:
            return [i for i in self._instincts if category in i.categories]
        return list(self._instincts)

    # ── Leasing ───────────────────────────────────────────────────────

    def lease(self, module_id: str, duration_hours: float = 1.0,
              leased_from: str = "unknown") -> Lease | None:
        """Lease an external memory module. Injects instincts temporarily."""
        # In production, this would fetch from a registry/marketplace.
        # For now, simulate loading a local module file.
        module_path = self.storage / f"modules/{module_id}.json"
        if not module_path.exists():
            return None
        
        with open(module_path) as f:
            data = json.load(f)
        
        instincts = [Instinct(**i) for i in data.get("instincts", [])]
        if not instincts:
            return None
        
        lease = Lease(
            module_id=module_id,
            leased_from=leased_from,
            leased_to="self",
            instincts=instincts,
            expires_at=time.time() + duration_hours * 3600,
        )
        self._leases.append(lease)
        return lease

    def eject_expired_leases(self) -> int:
        """Remove all expired leases. Returns count of ejected leases."""
        before = len(self._leases)
        self._leases = [l for l in self._leases if l.is_active]
        return before - len(self._leases)

    def get_active_leases(self) -> list[Lease]:
        return [l for l in self._leases if l.is_active]

    # ── Decay Engine ──────────────────────────────────────────────────

    def run_decay(self) -> dict:
        """Run the decay engine on all memories. Returns stats."""
        decayed = 0
        deleted = 0
        for sid, state in list(self._memories.items()):
            new_relevance = self._decay.apply(
                state.relevance,
                age_days=state.memory.age_days,
                recall_count=state.memory.recall_count,
                last_recalled=state.memory.last_recalled,
            )
            state.relevance = new_relevance
            state.is_decay = new_relevance < DECAY_THRESHOLD
            
            # Hard delete if relevance near zero AND never recalled
            if new_relevance < 0.01 and state.memory.recall_count == 0:
                del self._memories[sid]
                deleted += 1
            
            if state.is_decay and not state._was_decay:
                decayed += 1
            state._was_decay = state.is_decay
        
        self._save()
        return {"decayed": decayed, "deleted": deleted, "remaining": len(self._memories)}

    # ── Stats ─────────────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        active = sum(1 for s in self._memories.values() if not s.is_decay)
        decayed_count = sum(1 for s in self._memories.values() if s.is_decay)
        total_tokens_raw = sum(len(s.memory.content) // 4 for s in self._memories.values())
        total_tokens_instinct = sum(i.token_estimate for i in self._instincts)
        
        return {
            "total_memories": len(self._memories),
            "active": active,
            "decayed": decayed_count,
            "instincts": len(self._instincts),
            "raw_tokens": total_tokens_raw,
            "instinct_tokens": total_tokens_instinct,
            "compression_ratio": round(total_tokens_raw / max(1, total_tokens_instinct), 2),
            "active_leases": len(self.get_active_leases()),
        }

    # ── Persistence ───────────────────────────────────────────────────

    def _save(self):
        mems = {
            sid: {
                "memory": {
                    "content": s.memory.content,
                    "category": s.memory.category,
                    "importance": s.memory.importance,
                    "created_at": s.memory.created_at,
                    "recall_count": s.memory.recall_count,
                    "last_recalled": s.memory.last_recalled,
                    "tags": s.memory.tags,
                    "id": s.memory.id,
                },
                "relevance": s.relevance,
                "is_decay": s.is_decay,
                "compressed_to": s.compressed_to,
            }
            for sid, s in self._memories.items()
        }
        instincts = [
            {
                "text": i.text, "source_count": i.source_count,
                "categories": i.categories, "confidence": i.confidence,
                "created_at": i.created_at, "id": i.id,
            }
            for i in self._instincts
        ]
        with open(self.storage / "mind.json", "w") as f:
            json.dump({"memories": mems, "instincts": instincts}, f, indent=2)

    def _load(self):
        path = self.storage / "mind.json"
        if not path.exists():
            return
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        
        for mid, raw in data.get("memories", {}).items():
            mr = raw["memory"]
            mem = Memory(
                content=mr["content"], category=mr["category"],
                importance=mr["importance"], created_at=mr["created_at"],
                recall_count=mr["recall_count"], last_recalled=mr["last_recalled"],
                tags=mr["tags"], id=mr["id"],
            )
            state = MemoryState(
                memory=mem, relevance=raw["relevance"],
                is_decay=raw["is_decay"], compressed_to=raw.get("compressed_to"),
            )
            self._memories[mid] = state
        
        for ir in data.get("instincts", []):
            self._instincts.append(Instinct(**ir))
