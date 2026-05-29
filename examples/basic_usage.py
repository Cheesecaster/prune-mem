"""Example: using prune-mem to manage agent cognitive load."""

from prunemem import Mind

def main():
    mind = Mind(storage_path="~/.prunemem-example")

    # ── Phase 1: Agent logs interactions ──────────────────────────────
    print("=== Phase 1: Logging Memories ===")
    mind.remember("User asked about D3 scaleLinear vs ordinal",
                  category="coding", tags=["d3", "scales"])
    mind.remember("User rejected ordinal scale for bar charts",
                  category="coding", tags=["d3", "scales", "user-preference"])
    mind.remember("User prefers blue color palette for charts",
                  category="preference", tags=["design", "color"])
    mind.remember("User wants dark theme for dashboard",
                  category="preference", tags=["design", "theme"])
    mind.remember("Auth bug was CORS headers, not JWT logic",
                  category="debugging", tags=["auth", "cors"])
    mind.remember("Always check Access-Control-Allow-Origin first",
                  category="debugging", tags=["auth", "cors"])

    stats = mind.stats
    print(f"Memories: {stats['total_memories']}")
    print(f"Raw tokens: ~{stats['raw_tokens']}")

    # ── Phase 2: Distill → compress to instincts ─────────────────────
    print("\n=== Phase 2: Distilling Instincts ===")
    instincts = mind.distill()
    for i in instincts:
        print(f"  [{i.categories[0]}] {i.text}")

    stats = mind.stats
    print(f"Instincts: {stats['instincts']}")
    print(f"Instinct tokens: ~{stats['instinct_tokens']}")
    print(f"Compression ratio: {stats['compression_ratio']}x")

    # ── Phase 3: Run decay engine ────────────────────────────────────
    print("\n=== Phase 3: Running Decay Engine ===")
    decay_stats = mind.run_decay()
    print(f"Decayed: {decay_stats['decayed']}")
    print(f"Deleted: {decay_stats['deleted']}")
    print(f"Remaining: {decay_stats['remaining']}")

    # ── Phase 4: Retrieve relevant context ───────────────────────────
    print("\n=== Phase 4: Querying Memory ===")
    results = mind.retrieve("D3 bar chart colors")
    for r in results:
        print(f"  [{r.memory.category}] (relevance={r.relevance:.2f}) {r.memory.content}")

    # ── Phase 5: Publish & lease a module ────────────────────────────
    print("\n=== Phase 5: Memory Leasing ===")
    # Publish the coding instincts as a module
    mind._lease_proto.publish_module(
        module_id="d3-expert-v1",
        instincts=instincts,
        owner_id="goldie-agent",
        description="D3.js best practices distilled from study",
        price_per_hour=0.05,
    )

    modules = mind._lease_proto.list_modules()
    print(f"Published {len(modules)} module(s):")
    for m in modules:
        print(f"  {m['module_id']} — {m['instinct_count']} instincts @ ${m['price_per_hour']}/hr")

    # Show final stats
    print("\n=== Final Stats ===")
    s = mind.stats
    for k, v in s.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
