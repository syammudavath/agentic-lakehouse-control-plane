import importlib
import inspect
import json
import os
import urllib.request
from pathlib import Path

from core.skill_registry import SkillRegistry
from core.validator import validate_selection, verified_citations
from tools.duckdb_tools import lake_schema, lake_select, list_lake_tables
from tools.files import profile_file
from tools.rag import ingest, search
from tools.sqlite_tools import schema, select
from tools.web import run_web_search


class MainAgent:
    def __init__(self, llm, root, data_dir, doc_dir, chroma_dir, sqlite_db=None):
        self.llm = llm
        self.root = Path(root)
        self.data_dir = data_dir
        self.doc_dir = doc_dir
        self.chroma_dir = chroma_dir
        self.sqlite_db = sqlite_db
        self.registry = SkillRegistry(self.root / "skills")
        self.instructions = "\n".join(
            (self.root / "instructions" / name).read_text(encoding="utf-8")
            for name in ["GLOBAL.md", "SAFETY.md", "HALLUCINATION.md"]
        )
        self.history = []
        self.last_question = None
        self.memory_file = Path(self.doc_dir) / "learned_memory.txt"

    def _save_memory(self, fact):
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        clean_fact = fact.strip()
        with open(self.memory_file, "a", encoding="utf-8") as f:
            f.write(clean_fact + "\n")
        ingest(self.doc_dir, self.chroma_dir, self.memory_file.name)
        return f"Saved to long-term memory: '{clean_fact}'"

    def _record(self, q, a):
        self.last_question = q
        self.history.append((q, a))
        if len(self.history) > 8:
            self.history.pop(0)
        return a

    def _answer_general(self, question):
        ctx = ""
        if self.history:
            ctx = (
                "Recent chat:\n"
                + "\n".join(f"U: {q}\nA: {a}" for q, a in self.history[-4:])
                + "\n\n"
            )
        sys_prompt = (
            f"{self.instructions}\n\n"
            "You are a senior data and AI engineer. Answer clearly, concisely, and accurately. "
            "Do not speculate or suggest unsafe workarounds (such as concurrent writes to immutable files like Parquet). "
            'Return JSON: {"answer": "string"}'
        )
        res = self.llm.ask_json(
            sys_prompt,
            f"{ctx}Question: {question}",
        )
        ans = res.get("answer", "")
        return ans.strip() if isinstance(ans, str) and ans.strip() else "No answer generated."

    def run(self, question):
        q = question.strip()
        lq = q.lower()

        # 1. Self-learning: store new facts
        for p in ("remember ", "remember:", "learn ", "learn:", "note that "):
            if lq.startswith(p) and q[len(p):].strip():
                return self._record(q, self._save_memory(q[len(p):]))

        # 2. Self-learning: save user corrections
        for p in ("wrong:", "correction:", "that's wrong,", "actually,"):
            if lq.startswith(p) and q[len(p):].strip():
                note = (
                    f"For '{self.last_question}', correct answer: {q[len(p):].strip()}"
                    if self.last_question
                    else q[len(p):].strip()
                )
                return self._record(q, self._save_memory(note))

        # 3. Check learned memory first
        if self.memory_file.exists():
            hits = [
                i
                for i in (search(self.chroma_dir, q) or [])
                if i.get("id", "").startswith("learned_memory.txt")
            ]
            if hits:
                notes = "\n".join(f"- {m['text']}" for m in hits)
                chk = self.llm.ask_json(
                    'If notes answer the question, return {"found": true, "answer": "..."}. Else {"found": false, "answer": ""}.',
                    f"Notes:\n{notes}\n\nQuestion: {q}",
                )
                if chk.get("found") and str(chk.get("answer", "")).strip():
                    return self._record(q, f"{chk['answer'].strip()} [source:learned_memory.txt]")

        # 4. Route to skill & tool (with conversation context for follow-ups)
        skills = self.registry.discover()
        catalog = {k: v["description"] for k, v in skills.items()}
        recent_ctx = "\n".join(f"User: {hq}\nAssistant: {ha}" for hq, ha in self.history[-2:])
        router_prompt = (
            'Select one skill and tool. Return JSON {"skill":string,"tool":string,"argument":string}. '
            "Use tool='none' for general knowledge, architecture/conceptual questions (even if they mention parquet, tables, SQL, data lakes, or Databricks), or coding help unless a specific local file with an extension (like data.parquet) or local DB is explicitly named or the user asks to list local lake files. "
            "Resolve pronouns or short follow-ups using recent chat context. "
            "Tools: lakehouse -> lake_list (empty; list local Parquet/CSV/Delta files), lake_schema (exact filename or delta folder), or lake_select (exact DuckDB SQL SELECT query); "
            "sql -> sql_schema (empty; ONLY when inspecting a local SQLite DB) or sql_select (exact SQL); "
            "python -> profile_file (exact local filename with extension); "
            "rag -> rag_search (question about ingested docs) or ingest_document (filename); "
            "data_modeling -> profile_file (exact local filename with extension); "
            "databricks -> rag_search (question about local Databricks docs); "
            "web_search -> web_search (complete search query for live web/news/profiles/LinkedIn) or none (general knowledge). "
            "Available skills: " + json.dumps(catalog)
        )
        router_input = f"Recent chat:\n{recent_ctx}\n\nCurrent question: {q}" if recent_ctx else q

        try:
            choice = self.llm.ask_json(router_prompt, router_input)
            skill = choice.get("skill", "")
            tool = choice.get("tool", "none")
            argument = choice.get("argument", "")

            if tool == "none":
                local_hits = search(self.chroma_dir, q) or []
                if local_hits:
                    evidence = local_hits
                    tool = "rag_search"
                else:
                    return self._record(q, self._answer_general(q))

            if skill == "web_search" or tool == "web_search":
                skill = "web_search"
                tool = "web_search"
                evidence = run_web_search(argument or q)
            elif tool != "rag_search":
                skill, tool, argument = validate_selection(choice, skills)
                if tool == "lake_list":
                    evidence = list_lake_tables(self.data_dir)
                elif tool == "lake_schema":
                    arg_clean = argument.strip().strip("'\"")
                    if not arg_clean or not (Path(self.data_dir) / arg_clean).exists():
                        return self._record(q, self._answer_general(q))
                    evidence = lake_schema(self.data_dir, arg_clean)
                elif tool == "lake_select":
                    if not argument.strip():
                        return self._record(q, "Please provide the exact DuckDB SELECT query to run.")
                    evidence = lake_select(self.data_dir, argument)
                elif tool == "sql_select":
                    if not self.sqlite_db:
                        return self._record(q, self._answer_general(q))
                    if not argument.strip() or argument.strip() not in q:
                        return self._record(q, "Please provide the exact SELECT query to run.")
                    evidence = select(self.sqlite_db, self.data_dir, argument)
                elif tool == "sql_schema":
                    if not self.sqlite_db:
                        return self._record(q, self._answer_general(q))
                    evidence = schema(self.sqlite_db, self.data_dir)
                elif tool == "profile_file":
                    arg_clean = argument.strip()
                    if not arg_clean or "." not in arg_clean or not (Path(self.data_dir) / arg_clean).exists():
                        return self._record(q, self._answer_general(q))
                    evidence = profile_file(self.data_dir, arg_clean)
                elif tool == "ingest_document":
                    evidence = ingest(self.doc_dir, self.chroma_dir, argument)
                elif tool == "rag_search":
                    evidence = search(self.chroma_dir, argument or q)
                    if not evidence:
                        return self._record(q, self._answer_general(q))
                else:
                    return self._record(q, self._answer_general(q))
        except Exception as exc:
            return self._record(q, f"Unable to complete safely: {exc}")

        # 5. Generate final answer
        if tool == "rag_search":
            sources = "\n".join(f'[source:{i["id"]}] {i["text"]}' for i in evidence)
            ids = [i["id"] for i in evidence]
            prompt = (
                "Answer ONLY from retrieved passages with exact [source:id] citations. "
                "If missing, return 'Insufficient evidence in indexed documents.' "
                f"Valid IDs: {json.dumps(ids)}\nQuestion: {q}\nPassages:\n{sources}\n"
                'Return JSON: {"answer": "string"}'
            )
        else:
            prompt = (
                "Summarize the search/tool results clearly and accurately based strictly on the returned data. "
                "If multiple people or profiles appear in the results, list each match separately with their title/role, snippet details, and exact URL. "
                "Do not merge different people into one biography. "
                'Return JSON {"answer": "string"}.\n'
                f"Question: {q}\nResults:\n{json.dumps(evidence, default=str)[:16000]}"
            )

        try:
            sys_inst = self.instructions + "\n" + skills.get(skill, {}).get("instructions", "")
            res = self.llm.ask_json(sys_inst, prompt)
            answer = res.get("answer", "")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty answer")

            if tool == "rag_search":
                if answer.strip().lower().rstrip(".") == "insufficient evidence in indexed documents":
                    return self._record(q, self._answer_general(q))
                if not verified_citations(answer, evidence):
                    cites = ", ".join(f"[source:{i['id']}]" for i in evidence)
                    answer = f"{answer.strip()} {cites}"

            if tool == "web_search" and isinstance(evidence, list) and evidence:
                urls = [item.get("url") for item in evidence if item.get("url")]
                if urls and not any(u in answer for u in urls):
                    answer += "\n\nSources:\n" + "\n".join(f"- {u}" for u in urls[:3])

            return self._record(q, answer)
        except Exception as exc:
            return self._record(q, f"Tool output:\n{json.dumps(evidence, default=str)[:8000]}\nError: {exc}")


def _detect_model(url):
    preferred = ["qwen2.5:7b", "qwen2.5-coder:7b", "llama3.1:latest"]
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
            for pref in preferred:
                if pref in names:
                    return pref
            if names:
                return names[0]
    except Exception:
        pass
    return "qwen2.5:7b"


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL") or _detect_model(url)
    timeout = int(os.getenv("OLLAMA_TIMEOUT", "300"))

    llm = None
    for f in (root / "core").glob("*.py"):
        if not f.name.startswith("__"):
            mod = importlib.import_module(f"core.{f.stem}")
            for _, cls in inspect.getmembers(mod, inspect.isclass):
                if hasattr(cls, "ask_json"):
                    sig = inspect.signature(cls.__init__)
                    if "timeout" in sig.parameters:
                        llm = cls(url, model, timeout=timeout)
                    else:
                        llm = cls(url, model)
                        if hasattr(llm, "timeout"):
                            llm.timeout = timeout
                    break
        if llm:
            break

    data_dir = root / "data" if (root / "data").exists() else root
    doc_dir = root / "docs" if (root / "docs").exists() else data_dir
    chroma_dir = root / "chroma_db" if (root / "chroma_db").exists() else root / ".chroma"
    dbs = list(data_dir.glob("*.db")) + list(data_dir.glob("*.sqlite"))

    agent = MainAgent(llm, root, data_dir, doc_dir, chroma_dir, dbs[0] if dbs else None)
    print(f"Ollama Agent ({model}) ready. Commands: /skills, /memory, /quit")

    while True:
        try:
            user_in = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_in:
            continue
        if user_in == "/quit":
            break
        if user_in == "/skills":
            for k, v in agent.registry.discover().items():
                print(f"- {k}: {v.get('description', '')}")
            continue
        if user_in == "/memory":
            print(agent.memory_file.read_text(encoding="utf-8").strip() if agent.memory_file.exists() else "No memory yet.")
            continue
        print("AI>", agent.run(user_in))
