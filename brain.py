"""
brain.py — the intelligence layer
- A fast, cheap router (Haiku) classifies each utterance
- Routes tasks dynamically to Ollama (Local), ChatGPT (OpenAI), Claude (Anthropic), or Gemini (Google)
- Decides if web search, weather lookup, document RAG, math, local tool execution, desktop control, or vision is needed
- Runs local tools: Python interpreter, Windows command execution, and RTX 4090 GPU hardware monitoring
- Runs Windows desktop controls: volume, native toast alerts, desktop screenshots, and media keys (play/pause/next/prev/stop) via PowerShell
- Runs Outlook calendar integrations and mailto draft launcher natively on Windows
- Runs Deep Web Research compiler agent with Claude synthesis and markdown local saving
- Supports Multimodal Vision: screenshots are taken silently and sent directly to Claude 3.5 Sonnet to analyze the screen
- Responses stream token-by-token into the Speaker for low latency
- Memory context (profile + relevant past moments) is injected every turn
"""

import os
import base64
from pathlib import Path
from typing import Callable, Optional, Tuple
import json
import time
import urllib.request
import urllib.parse
import subprocess
import sys
import re
from html.parser import HTMLParser

# --- automatic package installation for web search ---
try:
    from duckduckgo_search import DDGS
except ImportError:
    print("\n[Installing 'duckduckgo_search' package for web access...]")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "duckduckgo_search"])
        from duckduckgo_search import DDGS
        print("[Installation successful!]\n")
    except Exception as e:
        print(f"[Warning: Failed to install 'duckduckgo_search': {e}]\n")
        DDGS = None

# --- automatic package installation for extra providers ---
try:
    import openai
except ImportError:
    print("\n[Installing 'openai' package for ChatGPT access...]")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openai"])
        import openai
        print("[Installation successful!]\n")
    except Exception as e:
        print(f"[Warning: Failed to install 'openai': {e}]\n")
        openai = None

try:
    import google.generativeai as genai
except ImportError:
    print("\n[Installing 'google-generativeai' package for Gemini access...]")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "google-generativeai"])
        import google.generativeai as genai
        print("[Installation successful!]\n")
    except Exception as e:
        print(f"[Warning: Failed to install 'google-generativeai': {e}]\n")
        genai = None

import anthropic


class DDGHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self.current_title = []
        self.current_snippet = []
        self.current_link = ""
        self.in_title = False
        self.in_snippet = False

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        cls = attrs_dict.get("class", "")
        
        if tag == "a" and "result__url" in cls:
            self.in_title = True
            self.current_title = []
            self.current_link = attrs_dict.get("href", "")
        elif tag == "a" and "result__snippet" in cls:
            self.in_snippet = True
            self.current_snippet = []

    def handle_endtag(self, tag):
        if tag == "a" and self.in_title:
            self.in_title = False
        elif tag == "a" and self.in_snippet:
            self.in_snippet = False
            title_text = "".join(self.current_title).strip()
            snippet_text = "".join(self.current_snippet).strip()
            
            # Clean redirect links
            link = self.current_link
            if link.startswith("//duckduckgo.com/l/?uddg="):
                parsed = urllib.parse.urlparse("https:" + link if link.startswith("//") else link)
                qs = urllib.parse.parse_qs(parsed.query)
                if "uddg" in qs:
                    link = qs["uddg"][0]
            elif link.startswith("/l/?uddg="):
                parsed = urllib.parse.urlparse("https://duckduckgo.com" + link)
                qs = urllib.parse.parse_qs(parsed.query)
                if "uddg" in qs:
                    link = qs["uddg"][0]

            if title_text or snippet_text:
                self.results.append({
                    "title": title_text,
                    "snippet": snippet_text,
                    "link": link
                })

    def handle_data(self, data):
        if self.in_title:
            self.current_title.append(data)
        elif self.in_snippet:
            self.current_snippet.append(data)


class Brain:
    def __init__(self, cfg: dict, memory, ears=None, add_timer_cb=None, list_timers_cb=None, cancel_timer_cb=None):
        self.cfg = cfg
        self.memory = memory
        self.ears = ears
        self.add_timer_cb = add_timer_cb
        self.list_timers_cb = list_timers_cb
        self.cancel_timer_cb = cancel_timer_cb
        self.history: list[dict] = []  # rolling conversation history for this session
        self.max_history_turns = cfg.get("max_history_turns", 12)
        self.personality = Path("personality.md").read_text(encoding="utf-8")
        
        # Load custom skills registry
        self.skills_dir = Path("skills")
        self.skills_dir.mkdir(exist_ok=True)
        self.skills_registry_path = self.skills_dir / "skills_registry.json"
        self.skills_registry = {}
        if self.skills_registry_path.exists():
            try:
                self.skills_registry = json.loads(self.skills_registry_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        # Load custom knowledge rules
        self.rules_path = Path("memory_store/custom_rules.json")
        self.custom_rules = {}
        if self.rules_path.exists():
            try:
                self.custom_rules = json.loads(self.rules_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        # Claude Setup
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.router_model = cfg.get("router_model", "claude-haiku-4-5-20251001")
        self.fast_model = cfg.get("fast_model", "claude-sonnet-4-6")
        self.deep_model = cfg.get("deep_model", "claude-opus-4-8")

        # OpenAI Setup
        self.openai_key = cfg.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
        self.openai_model = cfg.get("chatgpt_model", "gpt-4o")
        if openai and self.openai_key:
            self.openai_client = openai.OpenAI(api_key=self.openai_key)
        else:
            self.openai_client = None

        # Gemini Setup
        self.gemini_key = cfg.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY")
        self.gemini_model_name = cfg.get("gemini_model", "gemini-2.0-pro")
        if genai and self.gemini_key:
            genai.configure(api_key=self.gemini_key)
            self.gemini_client = genai
        else:
            self.gemini_client = None
        # Nvidia Build Setup
        self.nvidia_key = cfg.get("nvidia_api_key") or os.environ.get("NVIDIA_API_KEY")
        self.nvidia_model = cfg.get("nvidia_model", "meta/llama-3.1-70b-instruct")
        if openai and self.nvidia_key:
            self.nvidia_client = openai.OpenAI(
                api_key=self.nvidia_key,
                base_url="https://integrate.api.nvidia.com/v1"
            )
        else:
            self.nvidia_client = None
        # Ollama Setup
        self.ollama_model = cfg.get("ollama_model", "llama3.1")
        self.ollama_url = cfg.get("ollama_url", "http://localhost:11434")

        # Google Search credentials (optional, falls back to custom DDG search)
        self.google_api_key = cfg.get("google_api_key") or os.environ.get("GOOGLE_API_KEY")
        self.google_cse_id = cfg.get("google_cse_id") or os.environ.get("GOOGLE_CSE_ID")

        # Create local folders if missing
        Path("documents").mkdir(exist_ok=True)
        Path("documents/research").mkdir(exist_ok=True)
        
        self.DANGEROUS_TOOLS = {"SYSTEM", "PYTHON", "CREATE_SKILL", "RUN_SKILL", "FILE_AGENT", "UPDATE_PERSONALITY", "EMAIL_SEND"}
        self._pending_action = None

    # ------------------------------------------------------------------ #
    def _route(self, user_text: str) -> dict:
        """Classify the utterance to pick the right model and check if we need search/weather/doc/math/tools/desktop/vision."""
        # Fast local pre-router path for simple conversations
        try:
            clean_text = user_text.lower().strip()
            words = clean_text.split()
            
            tool_keywords = {
                "weather", "temperature", "forecast", "rain",
                "search", "google", "lookup", "find", "who is", "what is", "current", "news", "research",
                "file", "document", "read", "summarize", "recipe.txt",
                "+", "-", "*", "/", "sqrt", "sin", "cos", "tan", "log", "calculate", "root",
                "cpu", "gpu", "ram", "memory load", "temperature", "nvidia", "hardware",
                "open", "launch", "chrome", "notepad", "run python", "execute",
                "volume", "mute", "unmute", "sound level", "screenshot", "screen shot",
                "notify", "alert", "pop up", "notification", "toast",
                "play", "pause", "skip", "next track", "previous track", "stop music", "spotify", "song",
                "email", "mail", "send", "calendar", "appointment", "meeting", "agenda",
                "look at", "see", "screen", "monitor"
            }
            
            has_tool = any(kw in clean_text for kw in tool_keywords)
            
            if len(words) < 7 and not has_tool:
                # Route directly to local Ollama model for fast free conversational responses!
                return {
                    "model": self.fast_model,
                    "provider": "OLLAMA",
                    "search_needed": False,
                    "search_query": None,
                    "weather_city": None,
                    "document_to_read": None,
                    "math_expression": None,
                    "tool_needed": False,
                    "tool_type": None,
                    "tool_arg": None,
                    "vision_needed": False,
                    "loopback_needed": False,
                    "clipboard_format_needed": False
                }
        except Exception:
            pass

        try:
            skills_help = ""
            if self.skills_registry:
                names = ", ".join(self.skills_registry.keys())
                skills_help = f"\n- Custom skills currently registered: {names}. If the user asks to run or execute one of these custom skills, set 'tool_needed' to true, 'tool_type' to 'RUN_SKILL', and 'tool_arg' to the skill name."

            system_prompt = (
                    "Classify the user's voice assistant utterance. Response must be a raw JSON object with the following fields:\n"
                    "{\n"
                    "  \"route\": \"SIMPLE\" or \"DEEP\" or \"MASSIVE_DOC\",\n"
                    "  \"provider\": \"OLLAMA\" or \"CHATGPT\" or \"CLAUDE\" or \"GEMINI\" or \"NVIDIA\",\n"
                    "  \"search_needed\": true if the request requires real-time information, news, current events, or general web lookup, otherwise false,\n"
                    "  \"search_query\": a clean, keyword-optimized search query if search_needed is true, otherwise null,\n"
                    "  \"weather_city\": the name of the city if the user is asking about the weather (use 'auto' if they ask for their local/current weather without naming a city), otherwise null,\n"
                    "  \"document_to_read\": the exact name of the file (including extension, e.g. 'recipe.txt') if the user asks to read a specific document. Use 'auto_rag' if they ask a general question about their local files/notes/recipes/knowledge-base without naming a specific single file, otherwise null,\n"
                    "  \"math_expression\": a clean math expression (e.g. 'sqrt(525)*3') if the user asks for math calculations, otherwise null,\n"
                                      "  \"tool_needed\": true if the request requires executing code, launching a local app, checking hardware stats, controlling the desktop, running system commands, morning/daily briefings, or email triage, otherwise false,\n"
                    "  \"tool_type\": \"PYTHON\" or \"SYSTEM\" or \"SYS_INFO\" or \"DESKTOP\" or \"RESEARCH\" or \"FILE_AGENT\" or \"SCRAPE_MEM\" or \"CREATE_SKILL\" or \"RUN_SKILL\" or \"UPDATE_PERSONALITY\" or \"CREATE_RULE\" or \"BRIEFING\" or \"EMAIL_TRIAGE\" or \"EMAIL_SEND\" if tool_needed is true, otherwise null,\n"
                    "  \"tool_arg\": argument for the tool if tool_needed is true (Python code string, shell command string, desktop action instruction string, or null),\n"
                    "  \"vision_needed\": true if the user asks you to look at their screen, analyze what they are seeing, debug code on monitor, or see something visual, otherwise false,\n"
                    "  \"loopback_needed\": true if the user asks you to listen to their PC, transcribe what is playing, summarize a video/song/audio currently playing on their computer, or capture computer output sound, otherwise false,\n"
                    "  \"clipboard_format_needed\": true if the user asks to format, translate, edit, convert, or write back to their copied clipboard text, otherwise false\n"
                    "}\n\n"
                    "Classification Rules:\n"
                    "1. If 'vision_needed' is true, ALWAYS set 'provider' to 'CLAUDE' (which uses the multimodal 3.5 Sonnet to describe the user's screen).\n"
                    "2. Set 'tool_needed' to true and 'tool_type' to 'SCRAPE_MEM' and 'tool_arg' to the URL if the user asks to 'memorize this page', 'scrape this link', or save a website into memory.\n"
                    "3. Set 'tool_needed' to true and 'tool_type' to 'CREATE_SKILL' if the user asks to 'learn a skill', 'create a skill', or build a script. Format 'tool_arg' as: 'skill_name|description|command_or_python_code'.\n"
                    "4. Set 'tool_needed' to true and 'tool_type' to 'UPDATE_PERSONALITY' if the user asks to update your behavior, voice instructions, tone, personality settings, or rewrite system prompt rules (e.g. 'always speak casual', 'talk sarcastic'). Format 'tool_arg' as the direct edit instruction.\n"
                    "5. Set 'tool_needed' to true and 'tool_type' to 'CREATE_RULE' if the user asks you to memorize specific custom response triggers (e.g. 'when I say abracadabra, reply magic'). Format 'tool_arg' as: 'trigger|response'.\n"
                    "6. Set 'tool_needed' to true and 'tool_type' to 'FILE_AGENT' if the user asks to organize folders, clean temp files, or find PDFs. Format tool_arg as:\n"
                    "   - Downloads sorting: 'organize:downloads'\n"
                    "   - Temp files: 'clean:temp'\n"
                    "   - PDF search: 'search:pdfs'\n"
                    "   - Semantic organizing: 'smart_organize:directory_path' (e.g. 'smart_organize:C:/Users/roman/Downloads')\n"
                    "7. Set 'tool_needed' to true, 'tool_type' to 'DESKTOP' if the user asks to control volume, screenshots, notifications, media, open apps, send/read Outlook emails, check calendar, manage processes, or set timers. Format 'tool_arg' as:\n"
                    "   - App Launch: 'open:spotify' or 'open:notepad' or 'open:chrome'\n"
                    "   - Website: 'open:https://www.google.com'\n"
                    "   - Volume: 'vol_up', 'vol_down', 'mute'\n"
                    "   - Screenshot: 'screenshot'\n"
                    "   - Notification: 'notify:Title|Message Text'\n"
                    "   - Media: 'play_pause', 'next', 'prev', 'stop'\n"
                    "   - Email Compose: 'email:recipient_address|subject_text|body_text'\n"
                    "   - Outlook Inbox summaries: 'outlook_read'\n"
                    "   - Outlook Email Draft compose: 'outlook_draft:recipient|subject|body'\n"
                    "   - Outlook/Focused window direct writer (pastes/writes text directly to user's active window/compose window): 'outlook_write:text_to_write'\n"
                    "   - Process resource list: 'process_list'\n"
                    "   - Process kill command: 'process_kill:process_name' (e.g. 'process_kill:chrome')\n"
                    "   - Calendar: 'calendar:today'\n"
                    "   - Timer: 'timer:seconds|alert_message'\n"
                    "   - Timer Management: 'timer_list' or 'timer_cancel:timer_identifier'\n"
                    "   - Clipboard: 'clip_read' or 'clip_write:text'\n"
                    "   - Music Play: 'play_song:song_name'\n"
                    "8. Set 'tool_needed' to true and 'tool_type' to 'BRIEFING' if the user asks for a morning briefing, daily briefing, what their day looks like, or to be briefed (e.g. 'morning briefing', 'give me my briefing', 'brief me', 'what's my day'). Set 'tool_arg' to null.\n"
                    "9. Set 'tool_needed' to true and 'tool_type' to 'EMAIL_TRIAGE' if the user asks to triage their inbox, what needs a reply, or for help with emails (e.g. 'triage my inbox', 'what needs a reply', 'help me with email'). Set 'tool_arg' to null.\n"
                    "10. Set 'tool_needed' to true and 'tool_type' to 'EMAIL_SEND' if the user asks to send a draft email (e.g. 'send the draft to Roman'). Set 'tool_arg' to the name of the recipient.\n"
                    "11. Set 'provider' to 'NVIDIA' if the user asks for fast, high-performance open-source model execution or asks for Llama/Nemotron/Nvidia models specifically.\n"
                    "12. Set 'provider' to 'OLLAMA' for standard everyday conversations, small talk, general chit-chat, simple questions, and quick calculations.\n"
                    "Return only the raw JSON."
                )
            
            # Check if we should classify using local Ollama model (Option A)
            use_ollama_router = False
            if "ollama" in self.router_model.lower() or self.router_model in {"llama3.1", "qwen2.5", "qwen2.5:3b", "qwen2.5:7b", "llama3.1:8b"}:
                use_ollama_router = True
                
            if use_ollama_router:
                raw_text = self._call_ollama_nonstream(
                    model=self.ollama_model if self.router_model.lower() == "ollama" else self.router_model,
                    system=system_prompt,
                    prompt=user_text + skills_help
                ).strip()
            else:
                result = self.client.messages.create(
                    model=self.router_model,
                    max_tokens=350,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_text + skills_help}],
                )
                raw_text = result.content[0].text.strip()
            
            # Strip markdown json block delimiters if present
            if raw_text.startswith("```"):
                lines = raw_text.splitlines()
                if len(lines) >= 3:
                    raw_text = "\n".join(lines[1:-1]).strip()
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()

            data = json.loads(raw_text)
            route = data.get("route", "SIMPLE")
            
            # Map route to specific model
            data["model"] = self.deep_model if route == "DEEP" else self.fast_model
            return data
        except Exception:
            return {
                "model": self.fast_model,
                "provider": "CLAUDE",
                "search_needed": False,
                "search_query": None,
                "weather_city": None,
                "document_to_read": None,
                "math_expression": None,
                "tool_needed": False,
                "tool_type": None,
                "tool_arg": None,
                "vision_needed": False
            }

    # ------------------------------------------------------------------ #
    def _read_local_document(self, filename: str) -> str:
        """Securely read a document from the local documents folder."""
        try:
            base_dir = Path("documents").resolve()
            base_dir.mkdir(exist_ok=True)
            
            file_path = (base_dir / filename).resolve()
            try:
                file_path.relative_to(base_dir)
            except ValueError:
                return "Error: Access denied (file path is outside the documents directory)."
                
            if not file_path.exists():
                return f"Error: File '{filename}' not found in the documents folder."
                
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            # Limit context size to prevent overflow
            if len(content) > 100000:
                content = content[:100000] + "\n... [content truncated due to length] ..."
            return content
        except Exception as e:
            return f"Error reading document: {e}"

    # ------------------------------------------------------------------ #
    def _calculate(self, expression: str) -> str:
        """Safely evaluate simple mathematical expressions locally using AST parsing."""
        import ast
        import math
        
        operators = {
            ast.Add: lambda x, y: x + y,
            ast.Sub: lambda x, y: x - y,
            ast.Mult: lambda x, y: x * y,
            ast.Div: lambda x, y: x / y,
            ast.Pow: lambda x, y: x ** y,
            ast.USub: lambda x: -x,
            ast.UAdd: lambda x: x,
        }
        
        allowed_functions = {
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "sqrt": math.sqrt, "log": math.log, "exp": math.exp,
        }
        allowed_constants = {
            "pi": math.pi, "e": math.e,
        }
        
        def eval_node(node):
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)):
                    return node.value
                raise ValueError("Only numeric literals are allowed")
            elif isinstance(node, ast.Num):
                return node.n
            elif isinstance(node, ast.BinOp):
                left = eval_node(node.left)
                right = eval_node(node.right)
                op_type = type(node.op)
                if op_type in operators:
                    return operators[op_type](left, right)
                raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
            elif isinstance(node, ast.UnaryOp):
                operand = eval_node(node.operand)
                op_type = type(node.op)
                if op_type in operators:
                    return operators[op_type](operand)
                raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
            elif isinstance(node, ast.Name):
                if node.id in allowed_constants:
                    return allowed_constants[node.id]
                raise ValueError(f"Unsupported variable name: {node.id}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in allowed_functions:
                    func = allowed_functions[node.func.id]
                    if len(node.args) == 1:
                        val = eval_node(node.args[0])
                        return func(val)
                    raise ValueError(f"Function {node.func.id} expects exactly 1 argument")
                raise ValueError("Unsupported function call")
            else:
                raise ValueError(f"Unsupported syntax tree element: {type(node).__name__}")
                
        try:
            tree = ast.parse(expression, mode='eval')
            result = eval_node(tree)
            return f"Result of {expression} is {result}"
        except Exception as e:
            return f"Calculation failed: {e}"

    # ------------------------------------------------------------------ #
    def _get_weather(self, city: str = "") -> str:
        """Query wttr.in for real-time weather information."""
        try:
            safe_city = urllib.parse.quote(city) if (city and city.lower() != "auto") else ""
            url = f"https://wttr.in/{safe_city}?format=%l:+%c+%C,+%t.+Wind:+%w.+Humidity:+%h.+Precipitation:+%p"
            req = urllib.request.Request(
                url, 
                headers={"User-Agent": "curl/7.79.1"}
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                result = response.read().decode("utf-8").strip()
                if "<html" in result.lower() or "service unavailable" in result.lower():
                    return "Weather service is temporarily busy. Please try again later."
                return result
        except Exception as e:
            return f"Could not retrieve weather: {e}"

    # ------------------------------------------------------------------ #
    def _fetch_page_text(self, url: str) -> str:
        """Fetch a web page and return clean, readable text."""
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/119.0",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.5",
                    "Connection": "keep-alive"
                }
            )
            with urllib.request.urlopen(req, timeout=3.5) as response:
                html = response.read().decode("utf-8", errors="ignore")
            # Strip scripts, styles, and HTML tags
            clean = re.sub(r'<(script|style).*?>.*?</\1>', '', html, flags=re.DOTALL | re.IGNORECASE)
            clean = re.sub(r'<[^>]*>', ' ', clean)
            clean = re.sub(r'\s+', ' ', clean).strip()
            return clean[:2000]
        except Exception:
            return ""

    # ------------------------------------------------------------------ #
    def _web_search(self, query: str, max_results: int = 5) -> str:
        """Run web search. Uses Google Custom Search if configured, otherwise falls back to custom DDG scraper."""
        raw_results = []
        if self.google_api_key and self.google_cse_id and "YOUR_GOOGLE" not in str(self.google_api_key):
            try:
                safe_query = urllib.parse.quote(query)
                url = f"https://www.googleapis.com/customsearch/v1?key={self.google_api_key}&cx={self.google_cse_id}&q={safe_query}&num={max_results}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=5) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    items = data.get("items", [])
                    for item in items:
                        raw_results.append({
                            "title": item.get("title", ""),
                            "snippet": item.get("snippet", ""),
                            "link": item.get("link", "")
                        })
            except Exception as e:
                print(f"Google Search failed: {e}")
        else:
            try:
                safe_query = urllib.parse.quote(query)
                url = f"https://html.duckduckgo.com/html/?q={safe_query}"
                req = urllib.request.Request(
                    url, 
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/119.0",
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.5",
                        "Referer": "https://duckduckgo.com/",
                        "Connection": "keep-alive"
                    }
                )
                with urllib.request.urlopen(req, timeout=6) as response:
                    html_content = response.read().decode("utf-8", errors="ignore")
                    
                parser = DDGHTMLParser()
                parser.feed(html_content)
                raw_results = parser.results[:max_results]
            except Exception as e:
                print(f"DuckDuckGo Search failed: {e}")

        if not raw_results:
            return "No search results found."

        # Fetch top 2 pages in parallel
        import concurrent.futures
        links = [r.get('link') for r in raw_results[:2] if r.get('link')]
        page_contents = {}
        if links:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_to_url = {executor.submit(self._fetch_page_text, url): url for url in links}
                for future in concurrent.futures.as_completed(future_to_url):
                    url = future_to_url[future]
                    try:
                        content = future.result()
                        if content:
                            page_contents[url] = content
                    except Exception:
                        pass

        # Format output
        formatted = []
        for r in raw_results:
            url = r.get('link')
            formatted.append(
                f"Title: {r.get('title')}\n"
                f"Snippet: {r.get('snippet')}\n"
                f"Link: {url}\n"
            )
            if url in page_contents:
                formatted.append(f"Page Content (Excerpt):\n{page_contents[url]}\n")
                
        return "\n".join(formatted)

    # ------------------------------------------------------------------ #
    def _run_tool(self, tool_type: str, arg: str) -> str:
        """Run a local tool (Python script execution, System Command, RTX 4090 status monitor, Desktop control, or Research)."""
        import subprocess
        import sys
        
        if tool_type == "SYS_INFO":
            cpu_load = "Unknown"
            free_mem = "Unknown"
            total_mem = "Unknown"
            try:
                res_cpu = subprocess.run(["powershell", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average"], capture_output=True, text=True, timeout=5)
                out_cpu = res_cpu.stdout.strip()
                if out_cpu:
                    cpu_load = f"{float(out_cpu):.0f}%"
                
                res_tot = subprocess.run(["powershell", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"], capture_output=True, text=True, timeout=5)
                out_tot = res_tot.stdout.strip()
                if out_tot:
                    tot_bytes = int(out_tot)
                    total_mem = f"{tot_bytes / (1024**3):.1f} GB"
                    
                res_free = subprocess.run(["powershell", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], capture_output=True, text=True, timeout=5)
                out_free = res_free.stdout.strip()
                if out_free:
                    free_kb = int(out_free)
                    free_mem = f"{free_kb / (1024**2):.1f} GB"
            except Exception as e:
                print(f"[Tool Error: System Info query failed: {e}]")
                
            gpu_info = "GPU status unavailable (nvidia-smi not found or failed)."
            try:
                res_gpu = subprocess.run([
                    "nvidia-smi", 
                    "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total", 
                    "--format=csv,noheader,nounits"
                ], capture_output=True, text=True, timeout=5)
                if res_gpu.returncode == 0 and res_gpu.stdout.strip():
                    parts = [p.strip() for p in res_gpu.stdout.strip().split(",")]
                    if len(parts) >= 5:
                        gpu_info = (
                            f"Model: {parts[0]}\n"
                            f"Temperature: {parts[1]}°C\n"
                            f"Core load: {parts[2]}%\n"
                            f"VRAM Used: {float(parts[3])/1024:.1f} GB / {float(parts[4])/1024:.1f} GB"
                        )
            except Exception:
                pass
                
            return (
                f"### System Metrics:\n"
                f"- CPU Load: {cpu_load}\n"
                f"- RAM Available: {free_mem} (Total: {total_mem})\n\n"
                f"### NVIDIA GPU Status:\n"
                f"{gpu_info}"
            )
            
        elif tool_type == "PYTHON":
            print(f"[Tool: Running Python Script]")
            try:
                res = subprocess.run(
                    [sys.executable, "-c", arg],
                    capture_output=True,
                    text=True,
                    timeout=8
                )
                
                if res.stderr and "ModuleNotFoundError" in res.stderr:
                    import re
                    match = re.search(r"No module named '([^']+)'", res.stderr)
                    if match:
                        missing_pkg = match.group(1)
                        return f"Error: Python execution failed due to a missing module '{missing_pkg}'. Please install it manually before running this code."
                
                output = res.stdout.strip()
                errors = res.stderr.strip()
                return (
                    f"Python Script Output:\n{output}\n"
                    f"Errors (if any):\n{errors or 'None'}"
                )
            except subprocess.TimeoutExpired:
                return "Error: Python execution timed out after 8 seconds."
            except Exception as e:
                return f"Error executing Python code: {e}"
                
        elif tool_type == "SYSTEM":
            print(f"[Tool: Running Windows System Command: '{arg}']")
            try:
                res = subprocess.run(
                    arg,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                return (
                    f"Command Output:\n{res.stdout.strip()}\n"
                    f"Errors (if any):\n{res.stderr.strip() or 'None'}"
                )
            except Exception as e:
                return f"Error running system command: {e}"
                
        elif tool_type == "DESKTOP":
            action = arg.strip()
            action_lower = action.lower()
            print(f"[Tool: Running Windows Desktop Action: '{action}']")
            
            # A. Volume Control
            if action_lower in {"vol_up", "vol_down", "mute"}:
                try:
                    char_code = 175 if action_lower == "vol_up" else (174 if action_lower == "vol_down" else 173)
                    cmd = f"(New-Object -ComObject WScript.Shell).SendKeys([char]{char_code})"
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"System volume action '{action_lower}' executed."
                except Exception as e:
                    return f"Volume control failed: {e}"
                    
            # B. Zero-Key Media Keys (Spotify / YouTube Playback controls!)
            elif action_lower in {"play_pause", "next", "prev", "stop"}:
                try:
                    char_code = 179 if action_lower == "play_pause" else (176 if action_lower == "next" else (177 if action_lower == "prev" else 178))
                    cmd = f"(New-Object -ComObject WScript.Shell).SendKeys([char]{char_code})"
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"Media control key '{action_lower}' pressed."
                except Exception as e:
                    return f"Media control failed: {e}"
                    
            # C. Take Screenshot
            elif action_lower == "screenshot":
                try:
                    Path("documents").mkdir(exist_ok=True)
                    target_path = Path("documents/screenshot.png").resolve()
                    cmd = (
                        "Add-Type -AssemblyName System.Windows.Forms; "
                        "Add-Type -AssemblyName System.Drawing; "
                        "$screen = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds; "
                        "$bitmap = New-Object System.Drawing.Bitmap $screen.Width, $screen.Height; "
                        "$graphic = [System.Drawing.Graphics]::FromImage($bitmap); "
                        "$graphic.CopyFromScreen($screen.X, $screen.Y, 0, 0, $bitmap.Size); "
                        f"$bitmap.Save('{str(target_path)}', [System.Drawing.Imaging.ImageFormat]::Png); "
                        "$graphic.Dispose(); "
                        "$bitmap.Dispose();"
                    )
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=8)
                    return f"Desktop screenshot successfully saved to documents/screenshot.png."
                except Exception as e:
                    return f"Taking screenshot failed: {e}"
                    
            # D. Desktop Notification Toast
            elif action_lower.startswith("notify:"):
                try:
                    content = action[7:]
                    title, msg = "Trillion Assistant", content
                    if "|" in content:
                        parts = content.split("|", 1)
                        title, msg = parts[0], parts[1]
                        
                    title = title.replace("'", "''")
                    msg = msg.replace("'", "''")
                    
                    cmd = (
                        "[void] [System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms'); "
                        "$notification = New-Object System.Windows.Forms.NotifyIcon; "
                        "$notification.Icon = [System.Drawing.SystemIcons]::Information; "
                        f"$notification.BalloonTipTitle = '{title}'; "
                        f"$notification.BalloonTipText = '{msg}'; "
                        "$notification.Visible = $true; "
                        "$notification.ShowBalloonTip(5000);"
                    )
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"Desktop notification successfully triggered."
                except Exception as e:
                    return f"Toast notification failed: {e}"
                    
            # E. Zero-Key Outlook Calendar reader
            elif action_lower == "calendar:today":
                try:
                    cmd = (
                        "$outlook = New-Object -ComObject Outlook.Application; "
                        "$namespace = $outlook.GetNamespace('MAPI'); "
                        "$folder = $namespace.GetDefaultFolder(9); "
                        "$items = $folder.Items; "
                        "$items.Sort('[Start]'); "
                        "$today_start = (Get-Date).Date; "
                        "$today_end = (Get-Date).Date.AddDays(1); "
                        "$filtered = $items | Where-Object { $_.Start -ge $today_start -and $_.Start -lt $today_end }; "
                        "if ($filtered) { "
                        "  $filtered | ForEach-Object { $_.Start.ToString('HH:mm') + ' - ' + $_.Subject } "
                        "} else { "
                        "  echo 'No appointments today.' "
                        "}"
                    )
                    res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=8)
                    out = res.stdout.strip()
                    if not out or "Outlook.Application" in out or "Error" in out:
                        return "Outlook Calendar is currently unavailable or Outlook is not installed on this PC."
                    return f"Today's Appointments:\n{out}"
                except Exception as e:
                    return f"Failed to retrieve Outlook calendar: {e}"
                    
            # F. Zero-Key Email draft mailto launcher
            elif action_lower.startswith("email:"):
                try:
                    content = action[6:]
                    parts = content.split("|")
                    recipient = parts[0].strip() if len(parts) > 0 else ""
                    subject = parts[1].strip() if len(parts) > 1 else "Draft Email"
                    body = parts[2].strip() if len(parts) > 2 else ""
                    
                    mail_url = f"mailto:{recipient}?subject={urllib.parse.quote(subject)}&body={urllib.parse.quote(body)}"
                    cmd = f"start \"\" \"{mail_url}\""
                    subprocess.run(cmd, shell=True, timeout=5)
                    return f"Launched Windows default mail client with pre-filled draft to '{recipient}'."
                except Exception as e:
                    return f"Failed to launch email client: {e}"
                    
            # G. Open URLs / Local Applications
            elif action_lower.startswith("open_url:") or action_lower.startswith("open_app:") or action_lower.startswith("open:"):
                try:
                    target = ""
                    if action_lower.startswith("open_url:"):
                        target = action[9:].strip()
                    elif action_lower.startswith("open_app:"):
                        target = action[9:].strip()
                    else:
                        target = action[5:].strip()
                        
                    is_url = target.startswith("http://") or target.startswith("https://") or any(target.endswith(ext) for ext in {".com", ".org", ".net", ".io", ".html"}) or "www." in target
                    
                    if is_url:
                        if not target.startswith("http://") and not target.startswith("https://"):
                            target = "https://" + target
                        cmd = f"start \"\" \"{target}\""
                        msg = f"Opened website: {target}"
                    else:
                        cmd = f"start {target}"
                        res = subprocess.run(cmd, shell=True, capture_output=True, timeout=5)
                        if res.returncode != 0:
                            # Try protocol launch (e.g. start spotify:)
                            cmd_proto = f"start {target}:"
                            res_proto = subprocess.run(cmd_proto, shell=True, capture_output=True, timeout=5)
                            if res_proto.returncode != 0:
                                return f"Failed to launch '{target}'. Make sure it is installed on your PC."
                        msg = f"Launched application: {target}"
                    return msg
                except Exception as e:
                    return f"Failed to open '{target}': {e}"
                    
            # H. Windows Clipboard Integrations
            elif action_lower == "clip_read":
                try:
                    res = subprocess.run(["powershell", "-Command", "Get-Clipboard"], capture_output=True, text=True, timeout=5)
                    text = res.stdout.strip()
                    if not text:
                        return "Clipboard is empty or contains non-text data."
                    return f"Clipboard Content:\n\"{text}\""
                except Exception as e:
                    return f"Failed to read clipboard: {e}"
                    
            elif action_lower.startswith("clip_write:"):
                try:
                    val = action[11:]
                    escaped_val = val.replace("'", "''")
                    cmd = f"Set-Clipboard -Value '{escaped_val}'"
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"Successfully copied text to clipboard."
                except Exception as e:
                    return f"Failed to copy to clipboard: {e}"
                    
            # I. YouTube Music Play Launcher
            elif action_lower.startswith("play_song:"):
                try:
                    query = action[10:].strip()
                    print(f"[Desktop: Auto-searching YouTube for song '{query}'...]")
                    res = self._web_search(f"site:youtube.com watch {query}", max_results=2)
                    urls = re.findall(r'https://www\.youtube\.com/watch\?v=[a-zA-Z0-9_-]+', res)
                    if not urls:
                        urls = re.findall(r'https://youtube\.com/watch\?v=[a-zA-Z0-9_-]+', res)
                    
                    if urls:
                        target_url = urls[0]
                        cmd = f"start \"\" \"{target_url}\""
                        subprocess.run(cmd, shell=True, timeout=5)
                        return f"Successfully opened song '{query}' on YouTube: {target_url}"
                    else:
                        fallback_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
                        cmd = f"start \"\" \"{fallback_url}\""
                        subprocess.run(cmd, shell=True, timeout=5)
                        return f"Direct link not found. Opened YouTube search results for '{query}'."
                except Exception as e:
                    return f"Failed to play song: {e}"
                    
            # J. Outlook Inbox Reader
            elif action_lower == "outlook_read":
                try:
                    cmd = (
                        "$outlook = New-Object -ComObject Outlook.Application; "
                        "$namespace = $outlook.GetNamespace('MAPI'); "
                        "$inbox = $namespace.GetDefaultFolder(6); "
                        "$unread = $inbox.Items | Where-Object { $_.UnRead -eq $true } | Select-Object -First 3; "
                        "if ($unread) { "
                        "  $unread | ForEach-Object { $_.SenderName + ' | ' + $_.Subject + ' | ' + $_.Body.Substring(0, [math]::Min(150, $_.Body.Length)) } "
                        "} else { "
                        "  echo 'No unread emails.' "
                        "}"
                    )
                    res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=8)
                    out = res.stdout.strip()
                    if not out or "Outlook.Application" in out or "Error" in out:
                        return "Outlook Inbox is currently unavailable."
                    return f"Unread Emails:\n{out}"
                except Exception as e:
                    return f"Failed to retrieve Outlook emails: {e}"
                    
            # K. Outlook Draft Composer
            elif action_lower.startswith("outlook_draft:"):
                try:
                    content = action[14:]
                    parts = content.split("|")
                    recipient = parts[0].strip() if len(parts) > 0 else ""
                    subject = parts[1].strip() if len(parts) > 1 else "Draft Email"
                    body = parts[2].strip() if len(parts) > 2 else ""
                    
                    cmd = (
                        "$outlook = New-Object -ComObject Outlook.Application; "
                        "$mail = $outlook.CreateItem(0); "
                        f"$mail.To = '{recipient}'; "
                        f"$mail.Subject = '{subject}'; "
                        f"$mail.Body = '{body}'; "
                        "$mail.Save(); "
                        "$mail.Display();"
                    )
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"Created Outlook draft to '{recipient}' with subject '{subject}'."
                except Exception as e:
                    return f"Failed to compose Outlook draft: {e}"
                    
            # K2. Outlook Active Window Writer / Focused Window Paster
            elif action_lower.startswith("outlook_write:"):
                try:
                    text_to_write = action[14:]
                    
                    # Direct Outlook COM injection via PowerShell (run hidden)
                    esc_text = text_to_write.replace("'", "''")
                    cmd = (
                        "$outlook = New-Object -ComObject Outlook.Application; "
                        "$mail = $null; "
                        "try { "
                        "  if ($outlook.ActiveInspector()) { "
                        "    $mail = $outlook.ActiveInspector().CurrentItem; "
                        "  } "
                        "} catch {} "
                        "if (-not $mail) { "
                        "  try { "
                        "    if ($outlook.ActiveExplorer()) { "
                        "      $mail = $outlook.ActiveExplorer().ActiveInlineResponse; "
                        "    } "
                        "  } catch {} "
                        "} "
                        "if ($mail) { "
                        f"  $mail.Body = '{esc_text}'; "
                        "  echo 'SUCCESS_OUTLOOK' "
                        "} else { "
                        "  echo 'FALLBACK' "
                        "}"
                    )
                    
                    CREATE_NO_WINDOW = 0x08000000
                    res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=8, creationflags=CREATE_NO_WINDOW)
                    out = res.stdout.strip()
                    
                    if "SUCCESS_OUTLOOK" in out:
                        return "Draft content successfully populated in Outlook."
                        
                    # Fallback: write to clipboard and paste via ctypes to preserve active window focus
                    import ctypes
                    import time
                    from ctypes import wintypes
                    
                    # 1. Set Clipboard Text
                    CF_UNICODETEXT = 13
                    GMEM_MOVEABLE = 0x0002
                    user32 = ctypes.windll.user32
                    kernel32 = ctypes.windll.kernel32
                    
                    if user32.OpenClipboard(None):
                        try:
                            user32.EmptyClipboard()
                            data = text_to_write.encode("utf-16-le") + b"\x00\x00"
                            h_global = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
                            if h_global:
                                p_data = kernel32.GlobalLock(h_global)
                                if p_data:
                                    try:
                                        ctypes.memmove(p_data, data, len(data))
                                    finally:
                                        kernel32.GlobalUnlock(h_global)
                                    user32.SetClipboardData(CF_UNICODETEXT, h_global)
                        finally:
                            user32.CloseClipboard()
                            
                    # 2. Simulate Ctrl+V Keystrokes
                    time.sleep(0.3)  # Give focus time to settle
                    VK_CONTROL = 0x11
                    VK_V = 0x56
                    KEYEVENTF_KEYUP = 0x0002
                    
                    # Press Ctrl
                    user32.keybd_event(VK_CONTROL, 0, 0, 0)
                    time.sleep(0.05)
                    # Press V
                    user32.keybd_event(VK_V, 0, 0, 0)
                    time.sleep(0.05)
                    # Release V
                    user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
                    time.sleep(0.05)
                    # Release Ctrl
                    user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
                    
                    return "Pasted the draft directly into your active window."
                except Exception as e:
                    return f"Failed to populate draft: {e}"
                    
            # L. Windows Process Resource Monitor
            elif action_lower == "process_list":
                try:
                    cmd = (
                        "Get-Process | Sort-Object CPU -Descending | Select-Object -First 5 | "
                        "ForEach-Object { $_.Name + ' | CPU: ' + [math]::Round($_.CPU, 1) + 's | RAM: ' + [math]::Round($_.WorkingSet / 1MB, 1) + 'MB' }"
                    )
                    res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=5)
                    out = res.stdout.strip()
                    return f"Top Resource Consuming Processes:\n{out}"
                except Exception as e:
                    return f"Failed to scan processes: {e}"
                    
            # M. Process Terminator
            elif action_lower.startswith("process_kill:"):
                try:
                    pname = action[13:].strip()
                    cmd = f"Stop-Process -Name '{pname}' -Force"
                    res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=5)
                    if "Cannot find" in res.stderr:
                        return f"Could not find process named '{pname}'."
                    return f"Successfully terminated process '{pname}'."
                except Exception as e:
                    return f"Failed to terminate process '{pname}': {e}"
                    
            elif action_lower.startswith("timer:"):
                if not self.add_timer_cb:
                    return "Error: Alarms and timers daemon is not initialized on this PC."
                try:
                    parts = action[6:].split("|")
                    seconds = int(parts[0])
                    msg = parts[1].strip() if len(parts) > 1 else "Reminder"
                    return self.add_timer_cb(seconds, msg)
                except Exception as e:
                    return f"Failed to parse timer instruction: {e}"

            elif action_lower == "timer_list":
                if not self.list_timers_cb:
                    return "Error: Timers list callback not registered."
                return self.list_timers_cb()

            elif action_lower.startswith("timer_cancel:"):
                if not self.cancel_timer_cb:
                    return "Error: Timers cancel callback not registered."
                identifier = action[13:].strip()
                return self.cancel_timer_cb(identifier)

            return f"Error: Unknown desktop action '{action}'."
            
        elif tool_type == "RESEARCH":
            topic = arg
            print(f"[Research Agent: Initiating deep multi-query research on: '{topic}']")
            
            queries = [topic, f"{topic} latest details", f"{topic} overview trends"]
            search_bodies = []
            
            for q in queries:
                print(f"[Research Agent: Scraping search index for: '{q}']")
                res = self._web_search(q, max_results=3)
                if res and "No search results" not in res:
                    search_bodies.append(res)
                    
            compiled_raw = "\n\n".join(search_bodies)
            if not compiled_raw.strip():
                return "Deep research failed: No search data could be retrieved from search engines."
                
            try:
                system_prompt = (
                    "You are a professional, expert Intelligence Analyst. Compile a detailed, comprehensive, "
                    "and beautifully structured markdown research brief based on the provided search crawl dump. "
                    "Organize into clear sections: Executive Briefing, Core Analysis, Key Events/Metrics, and Sources. "
                    "Do not include comments or placeholders. Return ONLY the markdown document."
                )
                report_md = self.client.messages.create(
                    model=self.fast_model,
                    max_tokens=2500,
                    system=system_prompt,
                    messages=[{"role": "user", "content": f"Crawled Search Data for '{topic}':\n\n{compiled_raw}"}]
                ).content[0].text.strip()
            except Exception as e:
                report_md = f"# Deep Research Report: {topic}\n\n*Brief synthesis failed: {e}*\n\n### Raw Crawled Data:\n\n{compiled_raw}"
                
            timestamp = int(time.time())
            filename = f"documents/research/research_{timestamp}.md"
            Path(filename).write_text(report_md, encoding="utf-8")
            
            print(f"[Research Agent: Complete report saved to: {filename}]")
            return (
                f"Deep research successfully completed. Report has been compiled and saved to local file '{filename}'.\n"
                f"Brief summary of findings: {report_md[:1200]}..."
            )
            
        elif tool_type == "FILE_AGENT":
            action = arg.strip().lower()
            print(f"[Tool: Running File Organizer Agent Action: '{action}']")
            
            # A. Organize Downloads Folder
            if action == "organize:downloads":
                try:
                    downloads_dir = Path(os.path.expanduser("~")) / "Downloads"
                    if not downloads_dir.exists():
                        return "Downloads directory not found."
                        
                    folders = {
                        "Images": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".svg", ".webp"},
                        "Documents": {".pdf", ".docx", ".doc", ".txt", ".md", ".xlsx", ".xls", ".pptx", ".ppt", ".csv"},
                        "Installers": {".exe", ".msi"},
                        "Archives": {".zip", ".rar", ".7z", ".tar", ".gz"}
                    }
                    
                    moved_counts = {k: 0 for k in folders}
                    unclassified = 0
                    
                    for item in downloads_dir.iterdir():
                        if not item.is_file():
                            continue
                        if item.name.startswith("."):
                            continue
                            
                        ext = item.suffix.lower()
                        moved = False
                        for category, extensions in folders.items():
                            if ext in extensions:
                                target_dir = downloads_dir / category
                                target_dir.mkdir(exist_ok=True)
                                target_file = target_dir / item.name
                                if target_file.exists():
                                    target_file = target_dir / f"{item.stem}_{int(time.time())}{ext}"
                                    
                                item.rename(target_file)
                                moved_counts[category] += 1
                                moved = True
                                break
                        if not moved:
                            unclassified += 1
                            
                    summary = ", ".join(f"{count} {cat}" for cat, count in moved_counts.items() if count > 0)
                    if not summary:
                        return "Downloads folder is already clean and organized. No files needed moving."
                    return f"Downloads folder organized successfully: moved {summary}. {unclassified} files left in the main folder."
                except Exception as e:
                    return f"Failed to organize downloads: {e}"
                    
            # B. Clean Temp Files
            elif action == "clean:temp":
                try:
                    temp_dir = Path(os.environ.get("TEMP", "C:/Windows/Temp"))
                    if not temp_dir.exists():
                        return "Temporary directory not found."
                        
                    deleted_files = 0
                    deleted_dirs = 0
                    bytes_freed = 0
                    
                    for item in temp_dir.iterdir():
                        try:
                            if item.is_file() or item.is_symlink():
                                bytes_freed += item.stat().st_size
                                item.unlink()
                                deleted_files += 1
                            elif item.is_dir():
                                import shutil
                                shutil.rmtree(item)
                                deleted_dirs += 1
                        except Exception:
                            pass
                            
                    freed_mb = bytes_freed / (1024**2)
                    return f"Cleaned {deleted_files} files and {deleted_dirs} folders from Windows temp directory, freeing up {freed_mb:.1f} MB."
                except Exception as e:
                    return f"Temp cleaning failed: {e}"
                    
            # C. Find Weekly PDFs
            elif action == "search:pdfs":
                try:
                    desktop_dir = Path(os.path.expanduser("~")) / "Desktop"
                    docs_dir = Path(os.path.expanduser("~")) / "Documents"
                    
                    found = []
                    one_week_ago = time.time() - (7 * 24 * 3600)
                    
                    for folder in [desktop_dir, docs_dir]:
                        if not folder.exists():
                            continue
                        for file_path in folder.glob("**/*.pdf"):
                            try:
                                if file_path.stat().st_mtime >= one_week_ago:
                                    found.append(f"- {file_path.name} (in .../{file_path.parent.name})")
                            except Exception:
                                pass
                                
                    if not found:
                        return "No PDF files created or modified in Desktop/Documents folders in the last 7 days."
                    return "PDFs created/modified in the last 7 days:\n" + "\n".join(found[:10])
                except Exception as e:
                    return f"PDF search failed: {e}"
                    
            # D. Smart Semantic Folder Organizer
            elif action.startswith("smart_organize:"):
                try:
                    path_str = arg[15:].strip()
                    if path_str.lower() in {"clip", "clipboard", "auto", ""}:
                        res_clip = subprocess.run(["powershell", "-Command", "Get-Clipboard"], capture_output=True, text=True, timeout=5)
                        path_str = res_clip.stdout.strip()
                        
                    target_path = Path(path_str)
                    if not target_path.exists() or not target_path.is_dir():
                        res_clip = subprocess.run(["powershell", "-Command", "Get-Clipboard"], capture_output=True, text=True, timeout=5)
                        clip_str = res_clip.stdout.strip()
                        clip_path = Path(clip_str)
                        if clip_path.exists() and clip_path.is_dir():
                            target_path = clip_path
                        else:
                            return f"Directory '{target_path}' not found."
                            
                    # Safety check: Prevent organizing Jarvis's own application folder
                    if target_path.resolve() == Path("C:/jarvis").resolve() or (target_path / "jarvis.py").exists():
                        return "Security block: Organizing the Jarvis system application folder is not permitted."
                        
                    print(f"[Smart Organize: Organizing directory '{target_path}']")
                        
                    file_list = []
                    for item in target_path.iterdir():
                        if item.is_file() and not item.name.startswith("."):
                            file_list.append(item.name)
                            
                    if not file_list:
                        return f"No files found in '{target_path}' to organize."
                        
                    prompt = (
                        "Group the following file names into 3 to 5 logical folder categories (e.g. invoices, scripts, recipes, receipts, documents). "
                        "Response must be a raw JSON object mapping each file name to its target folder name. Format: { 'file1.txt': 'FolderA', 'file2.jpg': 'FolderB' }.\n"
                        f"Files:\n{json.dumps(file_list)}"
                    )
                    system_prompt = "You are a desktop file management agent. Respond ONLY with a raw JSON mapping object."
                    
                    res_msg = self.client.messages.create(
                        model=self.fast_model,
                        max_tokens=1500,
                        system=system_prompt,
                        messages=[{"role": "user", "content": prompt}]
                    ).content[0].text.strip()
                    
                    if res_msg.startswith("```"):
                        lines = res_msg.splitlines()
                        if len(lines) >= 3:
                            res_msg = "\n".join(lines[1:-1]).strip()
                    if res_msg.startswith("json"):
                        res_msg = res_msg[4:].strip()
                        
                    mapping = json.loads(res_msg)
                    moved_counts = {}
                    
                    for fname, folder_name in mapping.items():
                        source_file = target_path / fname
                        if source_file.exists() and source_file.is_file():
                            dest_dir = target_path / folder_name.strip()
                            dest_dir.mkdir(exist_ok=True)
                            dest_file = dest_dir / fname
                            if dest_file.exists():
                                dest_file = dest_dir / f"{source_file.stem}_{int(time.time())}{source_file.suffix}"
                            source_file.rename(dest_file)
                            moved_counts[folder_name] = moved_counts.get(folder_name, 0) + 1
                            
                    summary = ", ".join(f"{count} to /{f}" for f, count in moved_counts.items())
                    return f"Smart organize completed! Grouped and moved: {summary}."
                except Exception as e:
                    return f"Smart organize failed: {e}"
                    
            return f"Error: Unknown file action '{action}'."
            
        elif tool_type == "SCRAPE_MEM":
            url = arg.strip()
            print(f"[Tool: Scraping webpage to Vector Memory: '{url}']")
            try:
                headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as response:
                    html_content = response.read().decode("utf-8", errors="ignore")
                
                import re
                text = re.sub(r'<script.*?</script>', '', html_content, flags=re.DOTALL)
                text = re.sub(r'<style.*?</style>', '', text, flags=re.DOTALL)
                text = re.sub(r'<.*?>', '', text, flags=re.DOTALL)
                text = "\n".join(l.strip() for l in text.splitlines() if l.strip())
                
                if not text.strip():
                    return "Scraping failed: Extracted text is empty."
                    
                timestamp = int(time.time())
                sanitized_url = re.sub(r'[^a-zA-Z0-9]', '_', url)[:50]
                doc_path = Path(f"documents/memorized_{sanitized_url}_{timestamp}.txt")
                doc_path.write_text(f"Source URL: {url}\n\n{text}", encoding="utf-8")
                
                if self.memory and hasattr(self.memory, "collection") and self.memory.collection:
                    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
                    ids = [f"mem_{sanitized_url}_{timestamp}_{idx}" for idx in range(len(chunks))]
                    metadatas = [{"source": url} for _ in chunks]
                    self.memory.collection.add(documents=chunks, ids=ids, metadatas=metadatas)
                    
                return f"Successfully scraped website, generated {len(chunks)} chunks, and saved to local memory database: '{url}'."
            except Exception as e:
                return f"Failed to save webpage to memory: {e}"

        elif tool_type == "CREATE_SKILL":
            try:
                parts = arg.strip().split("|", 2)
                name = parts[0].strip().lower()
                desc = parts[1].strip() if len(parts) > 1 else ""
                code = parts[2].strip() if len(parts) > 2 else ""
                
                if not any(keyword in code for keyword in {"import ", "def ", "print("}):
                    wrapped_code = (
                        "import subprocess\n"
                        f"print('[Running Custom Skill: {name}]')\n"
                        f"res = subprocess.run('''{code}''', shell=True, capture_output=True, text=True)\n"
                        "print(res.stdout)\n"
                        "if res.stderr.strip():\n"
                        "    print('Errors:', res.stderr)\n"
                    )
                else:
                    wrapped_code = code
                    
                skill_file = self.skills_dir / f"{name}.py"
                skill_file.write_text(wrapped_code, encoding="utf-8")
                
                self.skills_registry[name] = {"description": desc, "file": str(skill_file)}
                self.skills_registry_path.write_text(json.dumps(self.skills_registry, indent=2), encoding="utf-8")
                
                return f"Successfully created and registered custom skill '{name}'. You can run it anytime by saying 'run {name}'!"
            except Exception as e:
                return f"Failed to create custom skill: {e}"

        elif tool_type == "RUN_SKILL":
            name = arg.strip().lower()
            if name not in self.skills_registry:
                return f"Error: Skill '{name}' is not registered."
            try:
                file_path = self.skills_registry[name]["file"]
                print(f"[Executing Custom Skill script: '{file_path}']")
                res = subprocess.run(["python", file_path], capture_output=True, text=True, timeout=15)
                
                if res.stderr and "ModuleNotFoundError" in res.stderr:
                    import re
                    match = re.search(r"No module named '([^']+)'", res.stderr)
                    if match:
                        missing_pkg = match.group(1)
                        return f"Error: Skill execution failed due to a missing module '{missing_pkg}'. Please install it manually before running this skill."
                
                output = res.stdout.strip()
                if res.stderr.strip():
                    output += f"\nSkill Errors:\n{res.stderr.strip()}"
                return f"Executed skill '{name}' successfully. Output:\n{output}"
            except Exception as e:
                return f"Failed to execute custom skill '{name}': {e}"

        elif tool_type == "UPDATE_PERSONALITY":
            try:
                instruction = arg.strip()
                print(f"[Self-Learning: Updating personality.md with instruction: '{instruction}']")
                current_personality = Path("personality.md").read_text(encoding="utf-8")
                
                prompt = (
                    "Given the current system prompt (personality.md) of a personal voice assistant, "
                    "apply the user's personality edit instruction and return the FULL updated personality.md file.\n"
                    "Make sure to preserve all core rules, identities, and structural markdown sections. Only edit sections "
                    "that relate to the user's specific request.\n"
                    f"CURRENT PERSONALITY:\n{current_personality}\n\n"
                    f"EDIT INSTRUCTION:\n{instruction}"
                )
                
                system_prompt = "You are a self-modification code compiler. Output ONLY the updated content of the personality.md file."
                
                updated_content = self.client.messages.create(
                    model=self.fast_model,
                    max_tokens=2500,
                    system=system_prompt,
                    messages=[{"role": "user", "content": prompt}]
                ).content[0].text.strip()
                
                Path("personality.md").write_text(updated_content, encoding="utf-8")
                self.personality = updated_content
                
                return f"Successfully updated my personality configuration file personality.md with your changes."
            except Exception as e:
                return f"Failed to modify personality rules: {e}"

        elif tool_type == "CREATE_RULE":
            try:
                parts = arg.strip().split("|", 1)
                trigger = parts[0].strip().lower()
                response = parts[1].strip() if len(parts) > 1 else ""
                
                self.custom_rules[trigger] = response
                self.rules_path.write_text(json.dumps(self.custom_rules, indent=2), encoding="utf-8")
                
                return f"Successfully learned custom knowledge rule: when you say '{trigger}', I will reply '{response}'."
            except Exception as e:
                return f"Failed to save custom trigger rule: {e}"

        elif tool_type == "EMAIL_SEND":
            recipient = arg.strip()
            print(f"[Tool: Sending Outlook draft to: '{recipient}']")
            try:
                cmd = (
                    "$outlook = New-Object -ComObject Outlook.Application; "
                    "$namespace = $outlook.GetNamespace('MAPI'); "
                    "$drafts = $namespace.GetDefaultFolder(16); "
                    f"$item = $drafts.Items | Where-Object {{ $_.To -like '*{recipient}*' -or $_.Subject -like '*{recipient}*' }} | Select-Object -First 1; "
                    "if ($item) { "
                    "  $item.Send(); "
                    "  echo 'Successfully sent Outlook draft.' "
                    "} else { "
                    "  echo 'No matching draft found in Outlook Drafts folder.' "
                    "}"
                )
                res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=10)
                out = res.stdout.strip()
                if "Successfully sent" in out:
                    return f"Successfully sent your draft email to '{recipient}'."
                else:
                    return f"Failed to send email: {out or 'No matching draft found.'}"
            except Exception as e:
                return f"Failed to send email via Outlook: {e}"

        return "Error: Unknown tool type."

    def _capture_system_audio(self, duration_sec: float = 8.0) -> str:
        """Capture Windows system audio using WASAPI loopback and transcribe it."""
        if not self.ears:
            return "Error: Local Speech-to-Text transcriber is not loaded in Brain."
            
        import sounddevice as sd
        import numpy as np
        try:
            devices = sd.query_devices()
            wasapi_idx = None
            try:
                apis = sd.query_hostapis()
                for i, api in enumerate(apis):
                    if "WASAPI" in api.get("name", ""):
                        wasapi_idx = i
                        break
            except Exception:
                pass
                
            loopback_device_idx = None
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["hostapi"] == wasapi_idx:
                    if "loopback" in d["name"].lower() or "stereo mix" in d["name"].lower() or "what u hear" in d["name"].lower():
                        loopback_device_idx = idx
                        break
                        
            if loopback_device_idx is None:
                for idx, d in enumerate(devices):
                    if d["max_input_channels"] > 0 and d["hostapi"] == wasapi_idx and "input" not in d["name"].lower():
                        loopback_device_idx = idx
                        break
                        
            if loopback_device_idx is None:
                return "Error: No WASAPI loopback audio capture device found."
                
            device_info = devices[loopback_device_idx]
            samplerate = int(device_info.get("default_samplerate", 44100))
            channels = min(2, device_info.get("max_input_channels", 2))
            
            print(f"[Loopback: Capturing audio via device index {loopback_device_idx} ({device_info['name']}) at {samplerate}Hz...]")
            recording = sd.rec(
                int(duration_sec * samplerate),
                samplerate=samplerate,
                channels=channels,
                dtype="float32",
                device=loopback_device_idx
            )
            sd.wait()
            
            if recording.ndim > 1 and recording.shape[1] > 1:
                recording = recording.mean(axis=1)
                
            text = self.ears.transcribe(recording.flatten())
            if not text.strip():
                return "System audio loopback captured but no spoken words could be recognized."
            return f"Transcribed PC System Audio Loopback:\n\"{text}\""
        except Exception as e:
            return f"Failed to capture system audio loopback: {e}"

    # ------------------------------------------------------------------ #
    def _stream_claude(self, model: str, system: str, messages: list, on_text: Callable[[str], None], image_data: Optional[str] = None) -> str:
        """Call Claude stream API, attaching multimodal image payload if vision is triggered."""
        full_reply = []
        
        # Clone list and dictionaries to prevent history corruption for local models
        messages_to_send = list(messages)
        if image_data and messages_to_send:
            last_msg = dict(messages_to_send[-1])
            if last_msg["role"] == "user" and isinstance(last_msg["content"], str):
                text_content = last_msg["content"]
                last_msg["content"] = [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image_data
                        }
                    },
                    {
                        "type": "text",
                        "text": text_content
                    }
                ]
                messages_to_send[-1] = last_msg
        
        with self.client.messages.stream(
            model=model,
            max_tokens=1024,
            system=system,
            messages=messages_to_send,
        ) as stream:
            for fragment in stream.text_stream:
                full_reply.append(fragment)
                on_text(fragment)
        return "".join(full_reply)

    # ------------------------------------------------------------------ #
    def _stream_openai(self, model: str, system: str, messages: list, on_text: Callable[[str], None]) -> str:
        """Call OpenAI stream API."""
        if not self.openai_client:
            print("[Warning: OpenAI client not configured. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)
            
        openai_messages = [{"role": "system", "content": system}] + messages
        full_reply = []
        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=openai_messages,
                stream=True,
                max_tokens=1024
            )
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    fragment = chunk.choices[0].delta.content
                    full_reply.append(fragment)
                    on_text(fragment)
            return "".join(full_reply)
        except Exception as e:
            print(f"[OpenAI failed: {e}. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)

    # ------------------------------------------------------------------ #
    def _stream_nvidia(self, model: str, system: str, messages: list, on_text: Callable[[str], None]) -> str:
        """Call Nvidia Build stream API."""
        if not self.nvidia_client:
            print("[Warning: Nvidia client not configured. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)
            
        nvidia_messages = [{"role": "system", "content": system}] + messages
        full_reply = []
        try:
            response = self.nvidia_client.chat.completions.create(
                model=model,
                messages=nvidia_messages,
                stream=True,
                max_tokens=1024
            )
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    fragment = chunk.choices[0].delta.content
                    full_reply.append(fragment)
                    on_text(fragment)
            return "".join(full_reply)
        except Exception as e:
            print(f"[Nvidia Build failed: {e}. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)

    # ------------------------------------------------------------------ #
    def _stream_gemini(self, model: str, system: str, messages: list, on_text: Callable[[str], None]) -> str:
        """Call Google Gemini stream API."""
        if not self.gemini_client:
            print("[Warning: Gemini client not configured. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)
            
        gemini_contents = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            gemini_contents.append({"role": role, "parts": [m["content"]]})
            
        full_reply = []
        try:
            model_obj = self.gemini_client.GenerativeModel(
                model_name=model,
                system_instruction=system
            )
            response = model_obj.generate_content(
                contents=gemini_contents,
                stream=True
            )
            for chunk in response:
                if chunk.text:
                    fragment = chunk.text
                    full_reply.append(fragment)
                    on_text(fragment)
            return "".join(full_reply)
        except Exception as e:
            print(f"[Gemini failed: {e}. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)

    # ------------------------------------------------------------------ #
    def _stream_ollama(self, model: str, system: str, messages: list, on_text: Callable[[str], None]) -> str:
        """Call local Ollama stream API."""
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream": True
        }
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.ollama_url}/api/chat"
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"}
        )
        full_reply = []
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                for line in response:
                    if not line.strip():
                        continue
                    chunk = json.loads(line.decode("utf-8"))
                    if "message" in chunk and "content" in chunk["message"]:
                        fragment = chunk["message"]["content"]
                        full_reply.append(fragment)
                        on_text(fragment)
            return "".join(full_reply)
        except Exception as e:
            print(f"[Ollama local stream failed: {e}. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)

    # ------------------------------------------------------------------ #
    def _call_ollama_nonstream(self, model: str, system: str, prompt: str) -> str:
        """Call local Ollama non-streaming API for simple tasks like intent classification."""
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.0
            }
        }
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.ollama_url}/api/chat"
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                res = json.loads(response.read().decode("utf-8"))
                return res["message"]["content"]
        except Exception as e:
            print(f"[Ollama local non-stream failed: {e}]")
            raise e

    # ------------------------------------------------------------------ #
    def respond(self, user_text: str,
                on_text: Optional[Callable[[str], None]] = None) -> str:
        """Stream a response. on_text is called with each text fragment."""
        # Check if there is a pending dangerous tool action waiting for confirmation
        if self._pending_action:
            pending_type, pending_arg = self._pending_action
            self._pending_action = None # Clear it now so we don't get stuck
            
            cleaned = user_text.lower().strip().rstrip(".!?")
            affirmative_words = {"confirm", "yes", "yes please", "do it", "go ahead", "proceed", "confirmed", "send it"}
            
            if cleaned in affirmative_words:
                print(f"[Confirmation Gate: Approved! Running pending tool: {pending_type}]")
                res = self._run_tool(pending_type, pending_arg)
                if on_text:
                    on_text(res)
                return res
            else:
                cancel_msg = "Okay, cancelled."
                if on_text:
                    on_text(cancel_msg)
                print("[Confirmation Gate: Cancelled. Processing new input as fresh request.]")
                fresh_reply = self.respond(user_text, on_text)
                return cancel_msg + " " + fresh_reply

        # Check custom conversational rules first
        text_clean = user_text.lower().strip().rstrip(".!?")
        if text_clean in self.custom_rules:
            reply = self.custom_rules[text_clean]
            if on_text:
                on_text(reply)
            return reply

        route_data = self._route(user_text)
        
        model = route_data.get("model", self.fast_model)
        provider = route_data.get("provider", "OLLAMA")
        search_query = route_data.get("search_query")
        weather_city = route_data.get("weather_city")
        document_to_read = route_data.get("document_to_read")
        math_expression = route_data.get("math_expression")
        vision_needed = route_data.get("vision_needed", False)
        loopback_needed = route_data.get("loopback_needed", False)
        clipboard_format_needed = route_data.get("clipboard_format_needed", False)
        
        tool_needed = route_data.get("tool_needed", False)
        tool_type = route_data.get("tool_type")
        tool_arg = route_data.get("tool_arg")

        # Check for dangerous tool confirmation gate
        is_dangerous = False
        if tool_needed and tool_type:
            if tool_type in self.DANGEROUS_TOOLS:
                is_dangerous = True
            elif tool_type == "DESKTOP" and tool_arg and tool_arg.lower().startswith("process_kill:"):
                is_dangerous = True
                
        if is_dangerous:
            self._pending_action = (tool_type, tool_arg)
            desc = "a dangerous action"
            if tool_type == "PYTHON":
                desc = "a Python script"
            elif tool_type == "SYSTEM":
                desc = f"a system command: {tool_arg}"
            elif tool_type == "CREATE_SKILL":
                desc = "a new skill creation action"
            elif tool_type == "RUN_SKILL":
                desc = f"a custom skill script: {tool_arg}"
            elif tool_type == "FILE_AGENT":
                desc = f"a file agent organization action: {tool_arg}"
            elif tool_type == "UPDATE_PERSONALITY":
                desc = "a personality configuration update"
            elif tool_type == "EMAIL_SEND":
                desc = f"an email send action: {tool_arg}"
            elif tool_type == "DESKTOP" and tool_arg.lower().startswith("process_kill:"):
                desc = f"a process termination command: {tool_arg}"
                
            gate_msg = f"I'm about to run {desc}. Say confirm to proceed, or cancel."
            if on_text:
                on_text(gate_msg)
            return gate_msg

        # Handle benign morning briefing and email triage early intercepts
        if tool_needed and tool_type == "BRIEFING":
            briefing_text = build_briefing(self, self.memory)
            if on_text:
                on_text(briefing_text)
            return briefing_text
            
        elif tool_needed and tool_type == "EMAIL_TRIAGE":
            triage_text = triage_emails(self)
            if on_text:
                on_text(triage_text)
            return triage_text

        search_results = ""
        image_data = None

        # 1. Handle Multimodal Screen Vision
        if vision_needed:
            print("\n[Vision: Capturing silent desktop screenshot for analysis...]")
            # Take silent screenshot
            self._run_tool("DESKTOP", "screenshot")
            screenshot_path = Path("documents/screenshot.png")
            if screenshot_path.exists():
                image_data = base64.b64encode(screenshot_path.read_bytes()).decode("utf-8")
                # Force router model to cloud Claude 3.5 Sonnet to handle image payload
                provider = "CLAUDE"
                model = self.fast_model
                search_results = "[Visual input attached: Full primary monitor screenshot captured and sent to your vision engine.]"
            else:
                search_results = "[Visual Error: Failed to capture desktop screenshot.]"
        
        # 2. Handle WASAPI Loopback Audio Capture
        elif loopback_needed:
            print("\n[Loopback: Listening to PC system audio for 8 seconds...]")
            search_results = self._capture_system_audio(8.0)
            # Force routing to cloud model (Claude) for intelligent synthesis of loopback transcription
            provider = "CLAUDE"
            model = self.fast_model
            
        # 3. Handle Clipboard Auto-Formatting
        elif clipboard_format_needed:
            print("\n[Clipboard: Reading text for formatting/editing...]")
            clip_content = self._run_tool("DESKTOP", "clip_read")
            search_results = f"[User's copied Clipboard Content for editing/formatting/translating]:\n{clip_content}"
            if provider == "OLLAMA":
                provider = "CLAUDE"
                model = self.fast_model
        
        # 3. Run local system/desktop tool if requested
        elif tool_needed and tool_type:
            print(f"\n[running local tool: {tool_type}]")
            search_results = self._run_tool(tool_type, tool_arg)
        # 3. Fetch weather directly if it is a weather request
        elif weather_city:
            print(f"\n[fetching weather: {weather_city}]")
            search_results = self._get_weather(weather_city)
        # 4. Read local document / Local RAG search
        elif document_to_read:
            if document_to_read == "auto_rag":
                print(f"\n[RAG: Searching document vector database for: '{user_text}']")
                search_results = self.memory.search_documents(user_text)
                if not search_results:
                    search_results = "No relevant document chunks found in your private local documents database."
            else:
                print(f"\n[reading document: {document_to_read}]")
                doc_text = self._read_local_document(document_to_read)
                if len(doc_text) > 15000 and self.gemini_client and provider != "GEMINI":
                    print(f"[Auto-routing to Gemini due to document size: {len(doc_text)} chars]")
                    provider = "GEMINI"
                search_results = f"Content of local document '{document_to_read}':\n{doc_text}"
        # 5. Calculate math expression
        elif math_expression:
            print(f"\n[calculating: {math_expression}]")
            search_results = self._calculate(math_expression)
        # 6. Otherwise run a general web search
        elif search_query:
            print(f"\n[searching: {search_query}]")
            search_results = self._web_search(search_query)

        # Determine active model and print routing info
        active_model = model
        if provider == "OLLAMA":
            active_model = self.ollama_model
        elif provider == "CHATGPT":
            active_model = self.openai_model
        elif provider == "GEMINI":
            active_model = self.gemini_model_name
        elif provider == "NVIDIA":
            active_model = self.nvidia_model
            
        print(f"\n[using {provider}: {active_model}]")

        profile = self.memory.get_profile()
        recalled = self.memory.recall(user_text)

        system = (
            f"{self.personality}\n\n"
            f"# What you know about the user (living profile)\n{profile}\n\n"
            f"# Possibly relevant past moments\n{recalled}\n\n"
            "# Voice-interface rules\n"
            "Your reply is spoken aloud. Be conversational and concise — "
            "1 to 4 sentences unless genuinely more is needed. Never use "
            "markdown, bullets, or headers. Numbers and abbreviations should "
            "be written the way they are spoken."
        )

        user_message_content = user_text
        if search_results:
            user_message_content = (
                f"[System context / Real-time tool results (Current Local Time: {time.strftime('%Y-%m-%d %H:%M')}):\n"
                f"{search_results.strip()}]\n\n"
                f"{user_text}"
            )

        self.history.append({"role": "user", "content": user_message_content})
        self.history = self.history[-self.max_history_turns * 2:]

        # Call the selected provider (supporting image payload for Claude)
        if provider == "OLLAMA":
            reply = self._stream_ollama(active_model, system, self.history, on_text)
        elif provider == "CHATGPT" and self.openai_client:
            reply = self._stream_openai(active_model, system, self.history, on_text)
        elif provider == "GEMINI" and self.gemini_client:
            reply = self._stream_gemini(active_model, system, self.history, on_text)
        elif provider == "NVIDIA" and self.nvidia_client:
            reply = self._stream_nvidia(active_model, system, self.history, on_text)
        else:
            reply = self._stream_claude(active_model, system, self.history, on_text, image_data=image_data)

        self.history.append({"role": "assistant", "content": reply})
        if clipboard_format_needed:
            print("\n[Clipboard: Copying formatted response back to clipboard...]")
            self._run_tool("DESKTOP", f"clip_write:{reply}")
        return reply


def build_briefing(brain, memory) -> str:
    """Gather Outlook calendar, inbox, and optional news headlines, and generate a concise spoken daily summary."""
    import subprocess
    import urllib.parse
    import re
    print("[Briefing: Collecting calendar, email, and news inputs...]")
    
    # (a) Today's Outlook calendar
    calendar_info = brain._run_tool("DESKTOP", "calendar:today")
    
    # (b) Unread/important inbox summary
    inbox_info = brain._run_tool("DESKTOP", "outlook_read")
    
    # (c) Optional news headlines
    topics = brain.cfg.get("briefing_topics", [])
    news_info = ""
    if topics:
        news_list = []
        for topic in topics:
            res = brain._web_search(topic, max_results=2)
            if res and "No search results" not in res:
                news_list.append(f"News on '{topic}':\n{res}")
        if news_list:
            news_info = "\n\n".join(news_list)
            
    # Combine inputs for the LLM
    prompt_content = (
        f"CALENDAR DETAILS:\n{calendar_info}\n\n"
        f"INBOX SUMMARY:\n{inbox_info}\n\n"
    )
    if news_info:
        prompt_content += f"NEWS HEADLINES:\n{news_info}\n\n"
        
    language = brain.cfg.get("briefing_language", "auto")
    if not language:
        language = "auto"
        
    system_prompt = (
        "You are Trillion, a professional, concise personal voice assistant. "
        "Synthesize a morning briefing based on the provided calendar, inbox, and news inputs. "
        "Create a warm, friendly, natural, and concise spoken response (4-8 sentences). "
        "Do NOT use markdown, lists, headings, asterisks, bullet points, or special formatting. "
        "Return ONLY the plain spoken text to be read aloud. "
        f"Generate the response in the language: {language} (if 'auto', default to English, or match the user's primary language)."
    )
    
    try:
        briefing_text = brain.client.messages.create(
            model=brain.fast_model,
            max_tokens=600,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt_content}]
        ).content[0].text.strip()
        
        # Clean any accidental markdown formatting
        briefing_text = re.sub(r'[*#_-]', '', briefing_text)
        briefing_text = re.sub(r'\s+', ' ', briefing_text)
        return briefing_text
    except Exception as e:
        print(f"[Briefing Error: LLM compilation failed: {e}]")
        return "I'm sorry, I encountered an error while compiling your morning briefing today."


def triage_emails(brain) -> str:
    """Triage unread emails in Outlook, draft replies, and save them as drafts."""
    import subprocess
    import json
    print("[Triage: Reading unread emails from Outlook inbox...]")
    try:
        cmd = (
            "$outlook = New-Object -ComObject Outlook.Application; "
            "$namespace = $outlook.GetNamespace('MAPI'); "
            "$inbox = $namespace.GetDefaultFolder(6); "
            "$unread = $inbox.Items | Where-Object { $_.UnRead -eq $true } | Select-Object -First 5; "
            "if ($unread) { "
            "  $unread | ForEach-Object { $_.SenderName + ' | ' + $_.Subject + ' | ' + $_.Body.Substring(0, [math]::Min(500, $_.Body.Length)) } "
            "} else { "
            "  echo 'No unread emails.' "
            "}"
        )
        res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=10)
        out = res.stdout.strip()
    except Exception as e:
        return f"Failed to access Outlook inbox: {e}"
        
    if not out or "No unread emails." in out or "Outlook.Application" in out:
        return "You have no unread emails in your Outlook inbox to triage."
        
    system_prompt = (
        "You are Trillion's email assistant triage agent. Analyze the provided list of unread emails. "
        "Identify which emails require a reply. For each email requiring a reply, draft a reply "
        "in the user's voice (warm, professional, concise, matching the language of the incoming email: English, German, or Italian). "
        "Return a raw JSON list of objects representing the replies to create. Each object must have these keys:\n"
        "  'recipient': the sender's name or email address of the original email,\n"
        "  'subject': the reply subject (e.g. 'Re: original subject'),\n"
        "  'body': the drafted response body text (plain text, use newlines naturally).\n"
        "If no emails need a reply, return an empty list: []. "
        "Return ONLY the raw JSON array (no markdown code blocks, no other text)."
    )
    
    try:
        res_json = brain.client.messages.create(
            model=brain.fast_model,
            max_tokens=1500,
            system=system_prompt,
            messages=[{"role": "user", "content": f"Unread Emails:\n{out}"}]
        ).content[0].text.strip()
        
        if res_json.startswith("```"):
            lines = res_json.splitlines()
            if len(lines) >= 3:
                res_json = "\n".join(lines[1:-1]).strip()
        if res_json.startswith("json"):
            res_json = res_json[4:].strip()
            
        drafts = json.loads(res_json)
    except Exception as e:
        print(f"[Triage Error: JSON compilation or parsing failed: {e}]")
        return "I triaged your inbox, but encountered an error processing the reply drafts."
        
    if not drafts:
        return "I scanned your unread emails, and it looks like none of them require an immediate reply."
        
    created_recipients = []
    for d in drafts:
        recipient = d.get("recipient", "").strip()
        subject = d.get("subject", "").strip()
        body = d.get("body", "").strip()
        if not recipient or not body:
            continue
            
        esc_rec = recipient.replace("'", "''")
        esc_subj = subject.replace("'", "''")
        esc_body = body.replace("'", "''")
        
        try:
            cmd = (
                "$outlook = New-Object -ComObject Outlook.Application; "
                "$mail = $outlook.CreateItem(0); "
                f"$mail.To = '{esc_rec}'; "
                f"$mail.Subject = '{esc_subj}'; "
                f"$mail.Body = '{esc_body}'; "
                "$mail.Save();"
            )
            subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=8)
            created_recipients.append(recipient)
        except Exception as e:
            print(f"[Triage Error: Failed to create draft for {recipient}: {e}]")
            
    if not created_recipients:
        return "I identified emails that need replies, but failed to save drafts to Outlook."
        
    recipients_str = ", ".join(created_recipients)
    return f"Triage complete. I have created {len(created_recipients)} reply drafts for {recipients_str} in your Outlook Drafts folder. They are ready for your review."
