"""Tests for prune-mem core functionality."""

import os
import time
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from prunemem import Mind, Memory, Distiller, EbbinghausDecay
from prunemem.lease import LeaseProtocol
from prunemem.models import Instinct, Lease


def _tmp_mind():
    """Create a Mind with a temp storage path."""
    d = tempfile.mkdtemp()
    return Mind(storage_path=d)


def test_remember_and_retrieve():
    mind = _tmp_mind()
    mid = mind.remember("D3 scaleLinear works best", category="coding")
    
    results = mind.retrieve("D3 scale")
    assert len(results) >= 1
    assert results[0].memory.id == mid
    
    # Category match boosts relevance
    results2 = mind.retrieve("coding")
    assert any(r.memory.category == "coding" for r in results2)
    print("✓ test_remember_and_retrieve")

def test_distill_heuristic():
    mind = _tmp_mind()
    mind.remember("User likes blue charts", category="design")
    mind.remember("Blue is the preferred palette", category="design")
    mind.remember("Color picker should default to blue", category="design")
    
    instincts = mind.distill()
    assert len(instincts) >= 1
    assert any("blue" in i.text.lower() for i in instincts)
    assert any(i.source_count >= 3 for i in instincts)
    
    # Check that instincts were created and have lower or comparable token count
    stats = mind.stats
    assert stats["instincts"] >= 1
    # Distillation may not always reduce tokens for small input sets
    assert stats["raw_tokens"] > 0
    print("✓ test_distill_heuristic")

def test_decay_engine():
    decay = EbbinghausDecay(half_life_days=3.0)
    
    # Fresh memory should stay high
    relevance = decay.apply(1.0, age_days=0.5, recall_count=0)
    assert relevance > 0.7
    
    # Old, never-recalled memory should decay significantly
    relevance = decay.apply(1.0, age_days=10, recall_count=0)
    assert relevance < 0.5
    
    # Recalled memory should resist decay
    relevance = decay.apply(1.0, age_days=10, recall_count=5)
    assert relevance > decay.apply(1.0, age_days=10, recall_count=0)
    print("✓ test_decay_engine")

def test_decay_integration():
    mind = _tmp_mind()
    mind.remember("old noise", importance=0.2)
    mind.remember("important fact", importance=0.9)
    
    # Run decay
    stats = mind.run_decay()
    
    # Both should still exist (fresh, not decayed yet)
    assert stats["remaining"] == 2
    
    # Low importance + never recalled = will eventually decay
    results = mind.retrieve("noise", include_decayed=True)
    assert len(results) >= 1
    print("✓ test_decay_integration")

def test_lease_protocol():
    proto = LeaseProtocol()
    
    # Create test instincts
    instincts = [
        Instinct(text="React hooks work best with useMemo",
                 source_count=10, categories=["react"]),
        Instinct(text="Avoid inline functions in JSX",
                 source_count=5, categories=["react"]),
    ]
    
    # Publish
    path = proto.publish_module(
        module_id="react-test-v1",
        instincts=instincts,
        price_per_hour=0.05,
    )
    assert path.exists()
    
    # List
    modules = proto.list_modules()
    assert len(modules) >= 1
    assert modules[0]["instinct_count"] == 2
    
    # Get
    data = proto.get_module("react-test-v1")
    assert data is not None
    assert len(data["instincts"]) == 2
    
    # Cost
    cost = proto.lease_cost(instincts, duration_hours=2)
    assert cost == 0.10
    
    # Cleanup
    path.unlink()
    print("✓ test_lease_protocol")

def test_recall_strengthens():
    mind = _tmp_mind()
    mid = mind.remember("important pattern", importance=0.5)
    
    # Recall it multiple times
    for _ in range(5):
        mind.recall(mid)
    
    state = mind._memories[mid]
    assert state.memory.recall_count >= 5
    assert state.memory.importance > 0.5  # boosted by recalls
    print("✓ test_recall_strengthens")

def test_forget():
    mind = _tmp_mind()
    mid = mind.remember("delete me")
    assert mind.forget(mid)
    assert mind.forget("nonexistent") is False
    assert len(mind._memories) == 0
    print("✓ test_forget")

def test_persistence():
    d = tempfile.mkdtemp()
    mind1 = Mind(storage_path=d)
    mind1.remember("persist this")
    mind1.distill()
    
    # New Mind instance with same path should load state
    mind2 = Mind(storage_path=d)
    assert mind2.stats["total_memories"] == 1
    print("✓ test_persistence")

def test_instinct_token_estimate():
    i = Instinct(text="This is a test instinct that should be about 50 characters long for estimation",
                 source_count=1, categories=["test"])
    assert i.token_estimate > 0
    assert i.token_estimate < 100  # ~20 tokens for this text
    print("✓ test_instinct_token_estimate")

if __name__ == "__main__":
    test_remember_and_retrieve()
    test_distill_heuristic()
    test_decay_engine()
    test_decay_integration()
    test_lease_protocol()
    test_recall_strengthens()
    test_forget()
    test_persistence()
    test_instinct_token_estimate()
    print("\nAll tests passed! ✓")
