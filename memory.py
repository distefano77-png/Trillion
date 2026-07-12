"""
memory.py — the soul of the project
Two layers, both stored locally on your PC:

1. Living profile (profile.md): durable facts, preferences, ongoing threads.
   Updated by a background Claude call after each exchange.
2. Episodic memory (ChromaDB): every exchange embedded and stored with a
   timestamp, retrieved by semantic similarity before each response.
3. Local Document RAG (ChromaDB): scans and indexes files (PDF, txt, md, py) in the documents/ directory
   automatically on startup, enabling semantic search over your local knowledge base.
"""

import datetime
import os
import json
import threading
from pathlib import Path
import urllib.request
import urllib.parse

import anthropic
import chromadb

PROFILE_PATH = Path("memory_store/profile.md")
DEFAULT_PROFILE = "# Profile\n(Nothing learned yet — this fills in over time.)\n"


class Memory:
    def __init__(self, cfg: dict):
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.update_model = cfg.get("router_model", "claude-haiku-4-5-20251001")

        db = chromadb.PersistentClient(path="memory_store/chroma")
        
        # Chroma's default embedding model runs locally — no data leaves the PC
        self.episodes = db.get_or_create_collection("episodes")
        self.documents = db.get_or_create_collection("documents")

        PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not PROFILE_PATH.exists():
            PROFILE_PATH.write_text(DEFAULT_PROFILE, encoding="utf-8")

        # Document indexing tracker
        self.tracker_path = Path("memory_store/indexed_files.json")
        # Run local RAG document scan as a continuous background daemon
        threading.Thread(target=self._rag_watcher_daemon, daemon=True).start()

    # ------------------------------------------------------------------ #
    def get_profile(self) -> str:
        return PROFILE_PATH.read_text(encoding="utf-8")

    def recall(self, query: str, n: int = 4) -> str:
        """Fetch past moments semantically related to the current utterance."""
        try:
            if self.episodes.count() == 0:
                return "(no past conversations yet)"
            results = self.episodes.query(
                query_texts=[query],
                n_results=min(n, self.episodes.count()),
            )
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            lines = [f"- [{m['when']}] {d}" for d, m in zip(docs, metas)]
            return "\n".join(lines)
        except Exception as e:
            print(f"[Memory Error: Recall failed: {e}]")
            return ""

    # ------------------------------------------------------------------ #
    def remember_exchange(self, user_text: str, reply: str):
        """Store the exchange and update the profile in the background."""
        try:
            when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            doc = f"User: {user_text}\nAssistant: {reply}"
            self.episodes.add(
                documents=[doc],
                metadatas=[{"when": when}],
                ids=[f"ep-{when}-{self.episodes.count()}"],
            )
        except Exception as e:
            print(f"[Memory Error: Failed to add exchange: {e}]")
            
        # Profile update must not block the voice loop
        threading.Thread(
            target=self._update_profile, args=(user_text, reply), daemon=True
        ).start()

    def _update_profile(self, user_text: str, reply: str):
        try:
            current = self.get_profile()
            result = self.client.messages.create(
                model=self.update_model,
                max_tokens=1500,
                system=(
                    "You maintain a concise living profile of a user for their "
                    "personal voice assistant. Given the current profile and the "
                    "latest exchange, return the FULL updated profile in markdown. "
                    "Add durable facts, preferences, people, projects, and ongoing "
                    "threads. Remove nothing unless contradicted. If nothing worth "
                    "keeping was learned, return the profile unchanged. Return "
                    "ONLY the profile text."
                ),
                messages=[{
                    "role": "user",
                    "content": (
                        f"CURRENT PROFILE:\n{current}\n\n"
                        f"LATEST EXCHANGE:\nUser: {user_text}\nAssistant: {reply}"
                    ),
                }],
            )
            new_profile = result.content[0].text
            if new_profile and len(new_profile.strip()) >= 20:
                import shutil
                backup_path = Path("memory_store/profile_backup.md")
                if PROFILE_PATH.exists():
                    shutil.copy(PROFILE_PATH, backup_path)
                
                temp_path = Path("memory_store/profile_temp.md")
                temp_path.write_text(new_profile, encoding="utf-8")
                if temp_path.exists():
                    if PROFILE_PATH.exists():
                        try:
                            PROFILE_PATH.unlink()
                        except Exception:
                            pass
                    temp_path.rename(PROFILE_PATH)
        except Exception:
            pass  # never let a memory update block the main assistant execution

    # ------------------------------------------------------------------ #
    def index_documents_folder(self):
        """Scan documents/ directory, check modified timestamps, chunk, and embed new/changed files."""
        try:
            doc_dir = Path("documents")
            doc_dir.mkdir(exist_ok=True)
            
            # Load indexing tracker metadata
            indexed_data = {}
            if self.tracker_path.exists():
                try:
                    indexed_data = json.loads(self.tracker_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            
            updated = False
            for file_path in doc_dir.glob("**/*"):
                if not file_path.is_file():
                    continue
                
                suffix = file_path.suffix.lower()
                if suffix not in {".txt", ".md", ".py", ".json", ".csv", ".pdf"}:
                    continue
                    
                mtime = file_path.stat().st_mtime
                rel_path = str(file_path.relative_to(doc_dir))
                
                # Check if file is new or modified
                if rel_path not in indexed_data or indexed_data[rel_path] < mtime:
                    print(f"[RAG: Ingesting & embedding '{rel_path}'...]")
                    self._index_file(file_path, rel_path)
                    indexed_data[rel_path] = mtime
                    updated = True
                    
            if updated:
                self.tracker_path.write_text(json.dumps(indexed_data), encoding="utf-8")
                print("[RAG: Document vector database fully updated.]")
        except Exception as e:
            print(f"[RAG Error: Document indexing failed: {e}]")

    def _index_file(self, file_path: Path, rel_path: str):
        """Read and chunk file contents, then add to vector store."""
        try:
            # 1. Extract content depending on file format
            if file_path.suffix.lower() == ".pdf":
                try:
                    import pypdf
                except ImportError:
                    import subprocess
                    import sys
                    print(f"[RAG: Installing 'pypdf' package dynamically to parse PDF '{rel_path}'...]")
                    try:
                        subprocess.check_call([sys.executable, "-m", "pip", "install", "pypdf"])
                        import pypdf
                    except Exception as e:
                        print(f"[RAG Warning: Failed to install 'pypdf': {e}]")
                        return
                
                try:
                    reader = pypdf.PdfReader(file_path)
                    content = ""
                    for page in reader.pages:
                        text = page.extract_text()
                        if text:
                            content += text + "\n"
                except Exception as e:
                    print(f"[RAG Warning: Failed to parse PDF '{rel_path}': {e}]")
                    return
            else:
                content = file_path.read_text(encoding="utf-8", errors="ignore")

            # 2. Chunking: 1000 characters with 200 overlap
            chunk_size = 1000
            overlap = 200
            chunks = []
            start = 0
            while start < len(content):
                end = start + chunk_size
                chunks.append(content[start:end])
                start += chunk_size - overlap

            # 3. Clean existing chunks of this file to prevent duplicates
            try:
                self.documents.delete(where={"file": rel_path})
            except Exception:
                pass

            # 4. Embed and store chunks in vector db
            if chunks:
                ids = [f"doc-{rel_path}-{i}" for i in range(len(chunks))]
                metadatas = [{"file": rel_path, "chunk_index": i} for i in range(len(chunks))]
                self.documents.add(
                    documents=chunks,
                    metadatas=metadatas,
                    ids=ids
                )
        except Exception as e:
            print(f"[RAG Warning: Failed to index file '{rel_path}': {e}]")

    def search_documents(self, query: str, n: int = 3) -> str:
        """Find the most semantically relevant document chunks for a query."""
        try:
            if self.documents.count() == 0:
                return ""
            results = self.documents.query(
                query_texts=[query],
                n_results=min(n, self.documents.count())
            )
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            
            lines = []
            for doc, meta in zip(docs, metas):
                lines.append(f"--- Content from local file '{meta['file']}': ---\n{doc.strip()}\n")
            return "\n".join(lines)
        except Exception as e:
            print(f"[RAG Error: Document search failed: {e}]")
            return ""

    def _rag_watcher_daemon(self):
        """Continuously scans the documents directory every 60 seconds to index new files."""
        import time
        while True:
            try:
                self.index_documents_folder()
            except Exception:
                pass
            time.sleep(60)
