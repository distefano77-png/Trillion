"""
core/memory.py — Hybrid Memory Engine
- Tier 1: Local Semantic Cache & Vector Store (ChromaDB) for short-term recall and document chunks (RAG).
- Tier 2: Cloud Context Offloader using Google Gemini Pro's 2-million token window for deep historical analysis.
"""

import datetime
import os
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
import google.generativeai as genai

PROFILE_PATH = Path("memory_store/profile.md")
DEFAULT_PROFILE = "# Profile\n(Nothing learned yet — this fills in over time.)\n"


class Memory:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.db_path = Path("memory_store/chroma")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize Local Chroma Client (Tier 1)
        self.chroma_client = chromadb.PersistentClient(path=str(self.db_path))
        self.episodes = self.chroma_client.get_or_create_collection("episodes")
        self.documents = self.chroma_client.get_or_create_collection("documents")
        
        # Profile initialization
        if not PROFILE_PATH.exists():
            PROFILE_PATH.write_text(DEFAULT_PROFILE, encoding="utf-8")

        # RAG Tracking
        self.tracker_path = Path("memory_store/indexed_files.json")
        
        # Initialize Gemini API Client (Tier 2)
        self.gemini_key = cfg.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY")
        self.gemini_model_name = cfg.get("gemini_model", "gemini-2.0-pro")
        if self.gemini_key:
            genai.configure(api_key=self.gemini_key)
            self.gemini_client = genai
        else:
            self.gemini_client = None

    def get_profile(self) -> str:
        """Retrieve local living markdown profile."""
        if PROFILE_PATH.exists():
            return PROFILE_PATH.read_text(encoding="utf-8")
        return DEFAULT_PROFILE

    def recall_local(self, query: str, n: int = 4) -> str:
        """Tier 1: Query local semantic cache for similar past conversation snippets."""
        try:
            if self.episodes.count() == 0:
                return "(No local episodes archived)"
            results = self.episodes.query(
                query_texts=[query],
                n_results=min(n, self.episodes.count())
            )
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            lines = [f"- [{m['when']}] {d}" for d, m in zip(docs, metas)]
            return "\n".join(lines)
        except Exception as e:
            print(f"[Memory Error: Local recall failed: {e}]")
            return ""

    def add_exchange(self, user_text: str, reply: str):
        """Append exchange to local ChromaDB semantic episodes."""
        try:
            when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            doc = f"User: {user_text}\nAssistant: {reply}"
            self.episodes.add(
                documents=[doc],
                metadatas=[{"when": when}],
                ids=[f"ep-{when}-{self.episodes.count()}"],
            )
        except Exception as e:
            print(f"[Memory Error: Failed to add local exchange: {e}]")

    async def get_all_episodes(self) -> str:
        """Fetch all historical conversation episodes stored in the local vector cache."""
        try:
            count = self.episodes.count()
            if count == 0:
                return "No conversation history recorded."
            results = self.episodes.get()
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])
            
            sorted_exchanges = sorted(
                zip(docs, metas),
                key=lambda x: x[1].get("when", "") if x[1] else ""
            )
            return "\n\n".join(f"[{item[1].get('when', 'Unknown Date')}]\n{item[0]}" for item in sorted_exchanges)
        except Exception as e:
            return f"Error retrieving local history: {e}"

    async def query_long_context(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """
        Tier 2: Offload deep long-context querying directly to Gemini Pro's 2M token window.
        Injects the entire conversational log + profile history.
        """
        if not self.gemini_client:
            return "Gemini API client not configured. Unable to perform long-context analysis."
        
        try:
            history = await self.get_all_episodes()
            profile = self.get_profile()
            
            full_context = (
                f"=== USER PROFILE ===\n{profile}\n\n"
                f"=== FULL CONVERSATION HISTORY ===\n{history}\n\n"
                f"=== USER QUERY ===\n{prompt}"
            )
            
            # Initialize model
            model = self.gemini_client.GenerativeModel(
                model_name=self.gemini_model_name,
                system_instruction=system_instruction
            )
            
            loop = asyncio.get_event_loop()
            # Run blocking API call in executor
            response = await loop.run_in_executor(
                None,
                lambda: model.generate_content(full_context)
            )
            return response.text if response.text else "No response returned from long-context engine."
        except Exception as e:
            return f"Failed to execute long-context offloading to Gemini: {e}"

    def index_documents_folder(self):
        """Tier 1 RAG: Scan documents/ directory and embed new/modified files."""
        try:
            doc_dir = Path("documents")
            doc_dir.mkdir(exist_ok=True)
            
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
                
                if rel_path not in indexed_data or indexed_data[rel_path] < mtime:
                    self._index_file(file_path, rel_path)
                    indexed_data[rel_path] = mtime
                    updated = True
                    
            if updated:
                self.tracker_path.write_text(json.dumps(indexed_data), encoding="utf-8")
        except Exception as e:
            print(f"[RAG Error: Document indexing failed: {e}]")

    def _index_file(self, file_path: Path, rel_path: str):
        try:
            if file_path.suffix.lower() == ".pdf":
                import pypdf
                reader = pypdf.PdfReader(file_path)
                content = ""
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        content += text + "\n"
            else:
                content = file_path.read_text(encoding="utf-8", errors="ignore")

            chunk_size = 1000
            overlap = 200
            chunks = []
            start = 0
            while start < len(content):
                end = start + chunk_size
                chunks.append(content[start:end])
                start += chunk_size - overlap

            try:
                self.documents.delete(where={"file": rel_path})
            except Exception:
                pass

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
