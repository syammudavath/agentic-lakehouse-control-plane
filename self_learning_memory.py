from self_learning_memory import LakehouseSelfLearningMemory

MEMORY = LakehouseSelfLearningMemory(ROOT, auto_heal_threshold=3)

def ask_ollama_diagnosis(signature: str, issue_summary: str) -> str:
    """Query ChromaDB episodic memory first, then enrich Ollama prompt with past verified fixes."""
    with _LLM_LOCK:
        past_fixes = MEMORY.recall_similar_fixes(signature, issue_summary, top_k=2)
        if past_fixes and past_fixes[0]["auto_heal_eligible"]:
            best = past_fixes[0]
            return (
                f"[LEARNED AUTO-POLICY | Approved {best['approval_count']}x] "
                f"Applying verified remediation: {best['action_taken']}"
            )

        if signature in _DIAGNOSIS_CACHE:
            return f"[CACHED] {_DIAGNOSIS_CACHE[signature]}"

        rag_context = (
            f"\nPreviously Approved Team Resolutions:\n{json.dumps(past_fixes, indent=2)}"
            if past_fixes
            else ""
        )
        # Include `rag_context` in your existing Ollama user message
