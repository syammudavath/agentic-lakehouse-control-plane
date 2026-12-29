import importlib
import inspect
import json
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import duckdb
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer
from self_learning_memory import LakehouseSelfLearningMemory

from main import MainAgent, _detect_model

EXPECTED_COLUMNS = {"job_id", "job_name", "status", "code", "duration_sec"}

FALLBACK_ACTIONS = {
    "EXECUTOR_OUT_OF_MEMORY": "Executor ran out of memory; increase executor memory overhead or repartition skewed keys.",
    "TASK_TIMEOUT": "Task exceeded allowed runtime; profile slow stages, check data skew, or increase timeout.",
    "SCHEMA_DRIFT": "Upstream producer omitted required columns; enforce schema validation at ingestion and quarantine batch.",
}

def load_agent(root: Path) -> MainAgent:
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
                    llm = cls(url, model, timeout=timeout) if "timeout" in sig.parameters else cls(url, model)
                    break
        if llm:
            break

    data_dir = root / "data"
    doc_dir = root / "docs" if (root / "docs").exists() else data_dir
    chroma_dir = root / "chroma_db" if (root / "chroma_db").exists() else root / ".chroma"
    return MainAgent(llm, root, data_dir, doc_dir, chroma_dir)

class LakehouseWatchdog(FileSystemEventHandler):
    def __init__(self, agent: MainAgent, incoming_dir: Path, processed_dir: Path, quarantine_dir: Path):
        self.agent = agent
        self.incoming_dir = incoming_dir
        self.processed_dir = processed_dir
        self.quarantine_dir = quarantine_dir
        self.lock = threading.Lock()
        self.diagnosis_cache: dict[str, str] = {}

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".parquet") and not Path(event.src_path).name.startswith("."):
            time.sleep(0.3)
            self.process_batch(Path(event.src_path))

    def on_moved(self, event):
        if not event.is_directory and event.dest_path.endswith(".parquet") and not Path(event.dest_path).name.startswith("."):
            time.sleep(0.2)
            self.process_batch(Path(event.dest_path))

    def process_existing(self):
        for p in sorted(self.incoming_dir.glob("*.parquet")):
            if not p.name.startswith("."):
                self.process_batch(p)

    def _get_diagnosis(self, cache_key: str, issue_summary: str, fallback_key: str) -> str:
        if cache_key in self.diagnosis_cache:
            return f"[CACHED] {self.diagnosis_cache[cache_key]}"

        prompt = (
            f"A real-time lakehouse ingestion check flagged an issue: {issue_summary}. "
            "Provide a concise 2-sentence root cause and exact remediation action for a Databricks/data engineer."
        )
        result = self.agent.run(prompt)
        if result.startswith("Unable to complete safely:"):
            return f"[RULE FALLBACK] {FALLBACK_ACTIONS.get(fallback_key, 'Inspect quarantined Parquet file and job logs.')}"

        self.diagnosis_cache[cache_key] = result
        return result

    def process_batch(self, file_path: Path):
        with self.lock:
            if not file_path.exists():
                return

            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] New batch arrived: {file_path.name}")
            con = duckdb.connect(":memory:")
            try:
                cols = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM '{file_path.as_posix()}'").fetchall()}
                missing = sorted(EXPECTED_COLUMNS - cols)
                if missing:
                    reason = f"Schema drift detected in {file_path.name}: missing columns {missing}"
                    self.quarantine_and_diagnose(
                        file_path,
                        reason,
                        cache_key=f"SCHEMA_DRIFT:{','.join(missing)}",
                        fallback_key="SCHEMA_DRIFT",
                    )
                    return

                failures = con.execute(
                    f"SELECT job_id, job_name, code, duration_sec FROM '{file_path.as_posix()}' "
                    "WHERE status = 'FAILED' OR duration_sec > 3000"
                ).fetchall()

                if failures:
                    job_name, code = failures[0][1], failures[0][2]
                    reason = f"Anomalies in {file_path.name}: {failures}"
                    self.quarantine_and_diagnose(
                        file_path,
                        reason,
                        cache_key=f"{job_name}:{code}",
                        fallback_key=code,
                    )
                else:
                    dest = self.processed_dir / file_path.name
                    shutil.move(str(file_path), str(dest))
                    print(f"  [OK] Healthy batch -> moved to {dest.relative_to(self.agent.root)}")
            except Exception as exc:
                self.quarantine_and_diagnose(
                    file_path,
                    f"Corrupt Parquet file {file_path.name}: {exc}",
                    cache_key="CORRUPT_PARQUET",
                    fallback_key="CORRUPT_PARQUET",
                )
            finally:
                con.close()

    def quarantine_and_diagnose(self, file_path: Path, issue_summary: str, cache_key: str, fallback_key: str):
        print(f"  [ALERT] {issue_summary}")
        diagnosis = self._get_diagnosis(cache_key, issue_summary, fallback_key)

        dest = self.quarantine_dir / file_path.name
        if file_path.exists():
            shutil.move(str(file_path), str(dest))

        report_path = self.quarantine_dir / f"{file_path.stem}_diagnosis.json"
        report_path.write_text(
            json.dumps(
                {
                    "timestamp": datetime.now().isoformat(),
                    "file": file_path.name,
                    "signature": cache_key,
                    "issue": issue_summary,
                    "ai_diagnosis": diagnosis,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  [QUARANTINED] Moved to {dest.name} | Diagnosis saved to {report_path.name}")
        print(f"  [AI DIAGNOSIS] {diagnosis}")

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    incoming = root / "data" / "incoming"
    processed = root / "data" / "processed"
    quarantine = root / "data" / "quarantine"
    for d in (incoming, processed, quarantine):
        d.mkdir(parents=True, exist_ok=True)

    # Set default model to qwen2.5:7b if not set in terminal
    if not os.getenv("OLLAMA_MODEL"):
        os.environ["OLLAMA_MODEL"] = "qwen2.5:7b"

    agent = load_agent(root)
    handler = LakehouseWatchdog(agent, incoming, processed, quarantine)
    observer = Observer()
    observer.schedule(handler, str(incoming), recursive=False)
    observer.start()
    print(f"Real-Time Lakehouse Watchdog ({os.environ['OLLAMA_MODEL']}) active on: {incoming}")

    handler.process_existing()
    print("Watching for new .parquet batches... (Press Ctrl+C to stop)")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
