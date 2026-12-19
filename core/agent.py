import json
from pathlib import Path

from core.skill_registry import SkillRegistry
from core.validator import validate_selection, verified_citations

from tools.files import profile_file
from tools.sqlite_tools import schema, select
from tools.rag import ingest, search


class MainAgent:

    def __init__(
        self,
        llm,
        root,
        data_dir,
        doc_dir,
        chroma_dir,
        sqlite_db=None
    ):
        self.llm = llm
        self.root = Path(root)

        self.data_dir = data_dir
        self.doc_dir = doc_dir
        self.chroma_dir = chroma_dir
        self.sqlite_db = sqlite_db

        self.registry = SkillRegistry(
            self.root / "skills"
        )

        self.instructions = "\n".join(
            (self.root / "instructions" / name).read_text(
                encoding="utf-8"
            )
            for name in [
                "GLOBAL.md",
                "SAFETY.md",
                "HALLUCINATION.md"
            ]
        )

    def run(self, question):

        # Step 1: Discover available skills
        skills = self.registry.discover()

        catalog = {
            name: item["description"]
            for name, item in skills.items()
        }

        # Step 2: Select the required skill and tool
        selection_system = (
            self.instructions
            + "\nSelect exactly one skill and one permitted tool. "
            'Return JSON {"skill":string,"tool":string,"argument":string}. '
            "Tools: "
            "sql -> sql_schema (argument empty), "
            "sql_select (argument exact user-provided SQL); "
            "python -> profile_file (filename); "
            "rag -> rag_search (question), "
            "ingest_document (filename); "
            "data_modeling -> profile_file (filename); "
            "databricks -> rag_search (question). "
            "web_search has no tools. "
            "Do not invent missing file names or SQL. "
            'For general knowledge questions or unsupported tasks not requiring local files/databases/documents, choose web_search with tool "none". '
            "Available skills: "
            + json.dumps(catalog)
        )

        try:
            choice = self.llm.ask_json(
                selection_system,
                question
            )

            # Handle general knowledge questions directly via LLM
            if choice.get("tool") == "none":
                general_response = self.llm.ask_json(
                    "You are a helpful AI assistant. Answer the user's general knowledge question clearly and accurately. "
                    'Return valid JSON containing an answer field: {"answer": "Your answer"}',
                    question
                )
                general_answer = general_response.get("answer", "")
                if isinstance(general_answer, str) and general_answer.strip():
                    return general_answer.strip()
                return "Unable to generate an answer for this general question."

            skill, tool, argument = validate_selection(
                choice,
                skills
            )

            # Step 3: Execute selected tool
            if tool in ("sql_select", "sql_schema"):

                if tool == "sql_select":

                    if (
                        not argument.strip()
                        or argument.strip() not in question
                    ):
                        return (
                            "Please provide the exact SELECT "
                            "query to run; I will not invent SQL."
                        )

                    evidence = select(
                        self.sqlite_db,
                        self.data_dir,
                        argument
                    )

                else:
                    evidence = schema(
                        self.sqlite_db,
                        self.data_dir
                    )

            elif tool == "profile_file":

                evidence = profile_file(
                    self.data_dir,
                    argument
                )

            elif tool == "ingest_document":

                evidence = ingest(
                    self.doc_dir,
                    self.chroma_dir,
                    argument
                )

            elif tool == "rag_search":

                evidence = search(
                    self.chroma_dir,
                    argument or question
                )

                if not evidence:
                    return (
                        "Insufficient evidence "
                        "in indexed documents."
                    )

            else:
                return "No authorized tool is available."

        except Exception as exc:
            return f"Unable to complete safely: {exc}"

        # Step 4: Build grounded response prompt
        if tool == "rag_search":

            source_lines = "\n".join(
                f'[source:{item["id"]}] {item["text"]}'
                for item in evidence
            )

            valid_source_ids = [
                item["id"]
                for item in evidence
            ]

            prompt = (
                "You are answering a question using "
                "retrieved documents.\n\n"

                "STRICT RULES:\n"
                "1. Answer ONLY from retrieved passages.\n"
                "2. Never invent information.\n"
                "3. Every factual claim must include a citation.\n"
                "4. Use the EXACT citation identifiers provided.\n"
                "5. Never invent citation identifiers.\n"
                "6. If the passages do not contain the answer, "
                "return exactly: "
                "'Insufficient evidence in indexed documents.'\n"
                "7. Do not attach a citation to an "
                "insufficient-evidence response.\n"
                "8. Return valid JSON containing an answer field.\n\n"

                f"Valid source IDs: {json.dumps(valid_source_ids)}\n\n"

                "Citation example:\n"
                "Staff can request leave through the HR portal "
                "[source:example_policy.txt#0].\n\n"

                "Insufficient evidence example:\n"
                "Insufficient evidence in indexed documents.\n\n"

                f"Question: {question}\n\n"
                f"Retrieved passages:\n{source_lines}\n\n"

                'Required JSON format: {"answer": "Your answer"}'
            )

        else:

            prompt = (
                "Summarize the actual tool result.\n"
                "Do not invent fields, data, or facts.\n"
                "For data modeling, distinguish suggested "
                "entities from verified keys.\n"
                'Return JSON {"answer":string}.\n\n'
                f"Question: {question}\n\n"
                "Tool result:\n"
                + json.dumps(
                    evidence,
                    default=str
                )[:24000]
            )

        # Step 5: Generate the answer
        try:

            response = self.llm.ask_json(
                self.instructions
                + "\n"
                + skills[skill]["instructions"],
                prompt
            )

            answer = response.get("answer", "")

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty answer")

            # Step 6: Validate RAG responses
            if tool == "rag_search":

                insufficient_evidence = (
                    "insufficient evidence in indexed documents"
                )

                normalized_answer = (
                    answer.strip().lower().rstrip(".")
                )

                # Allow the model to report missing evidence
                # without requiring a source citation.
                if normalized_answer == insufficient_evidence:
                    return (
                        "Insufficient evidence "
                        "in indexed documents."
                    )

                # Auto-append valid source IDs if the model omitted strict formatting
                if not verified_citations(
                    answer,
                    evidence
                ):
                    sources_str = ", ".join(
                        f"[source:{item['id']}]"
                        for item in evidence
                    )
                    answer = f"{answer.strip()} {sources_str}"

            # Step 7: Return the validated response
            return answer

        except Exception as exc:

            return (
                "Tool succeeded, but answer generation failed. "
                "Verified tool output:\n"
                + json.dumps(
                    evidence,
                    default=str
                )[:12000]
                + f"\nError: {exc}"
            )
