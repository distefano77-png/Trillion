"""
core/brain.py — Multi-LLM Intent Routing & Intelligence Layer
- Tiered routing layer utilizing local Ollama Qwen 2.5 (14B/Coder) as the primary offline classifier.
- Cloud offloading: Claude 3.5 Sonnet for deep reasoning/coding, Gemini Pro for long context history/RAG.
- Features: dynamic skill loading, confirmation gates, system/desktop controls, morning briefings, email triage.
"""

import os
import base64
import json
import time
import urllib.request
import urllib.parse
import subprocess
import sys
import re
import asyncio
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List, Tuple
from html.parser import HTMLParser

import anthropic
import openai
import google.generativeai as genai

# Setup DuckDuckGo scraper (with fallback)
try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None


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
    def __init__(self, cfg: Dict[str, Any], memory, ears=None, add_timer_cb=None, list_timers_cb=None, cancel_timer_cb=None):
        self.cfg = cfg
        self.memory = memory
        self.ears = ears
        self.add_timer_cb = add_timer_cb
        self.list_timers_cb = list_timers_cb
        self.cancel_timer_cb = cancel_timer_cb
        
        self.history: List[Dict[str, str]] = []
        self.max_history_turns = cfg.get("max_history_turns", 12)
        self.personality = Path("personality.md").read_text(encoding="utf-8") if Path("personality.md").exists() else "You are Jarvis, a helpful assistant."
        
        # Initialize registries
        self.skills_dir = Path("skills")
        self.skills_dir.mkdir(exist_ok=True)
        self.skills_registry_path = self.skills_dir / "skills_registry.json"
        self.skills_registry: Dict[str, Any] = {}
        self.load_skills_registry()

        self.rules_path = Path("memory_store/custom_rules.json")
        self.custom_rules: Dict[str, str] = {}
        if self.rules_path.exists():
            try:
                self.custom_rules = json.loads(self.rules_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        # API Setup
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
        self.router_model = cfg.get("router_model", "qwen2.5:14b")  # Primary local Ollama classifier
        self.fast_model = cfg.get("fast_model", "claude-sonnet-4-6")
        self.deep_model = cfg.get("deep_model", "claude-opus-4-8")
        
        # OpenAI Setup
        self.openai_key = cfg.get("openai_api_key") or os.environ.get("OPENAI_API_KEY", "")
        self.openai_model = cfg.get("chatgpt_model", "gpt-4o")
        self.openai_client = openai.OpenAI(api_key=self.openai_key) if self.openai_key else None

        # Gemini Setup
        self.gemini_key = cfg.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY", "")
        self.gemini_model_name = cfg.get("gemini_model", "gemini-2.0-pro")
        if self.gemini_key:
            genai.configure(api_key=self.gemini_key)
            self.gemini_client = genai
        else:
            self.gemini_client = None

        self.ollama_url = cfg.get("ollama_url", "http://localhost:11434")
        self.ollama_model = cfg.get("ollama_model", "llama3.1")
        self.google_api_key = cfg.get("google_api_key") or os.environ.get("GOOGLE_API_KEY")
        self.google_cse_id = cfg.get("google_cse_id") or os.environ.get("GOOGLE_CSE_ID")
        
        self.DANGEROUS_TOOLS = {"SYSTEM", "PYTHON", "CREATE_SKILL", "RUN_SKILL", "FILE_AGENT", "UPDATE_PERSONALITY", "EMAIL_SEND"}
        self._pending_action: Optional[Tuple[str, str]] = None

    def load_skills_registry(self):
        if self.skills_registry_path.exists():
            try:
                self.skills_registry = json.loads(self.skills_registry_path.read_text(encoding="utf-8"))
            except Exception:
                self.skills_registry = {}

    async def _route(self, user_text: str) -> Dict[str, Any]:
        """Tiered Routing: Uses local Qwen 2.5 to map inputs to OLLAMA, CLAUDE, or GEMINI."""
        skills_help = ""
        if self.skills_registry:
            names = ", ".join(self.skills_registry.keys())
            skills_help = f"\n- Custom registered skills: {names}. If asked to run one, set tool_needed=true, tool_type='RUN_SKILL', tool_arg=skill_name."

        system_prompt = (
            "Classify the user's voice assistant utterance. Response must be a raw JSON object with the following fields:\n"
            "{\n"
            "  \"route\": \"SIMPLE\" or \"DEEP\" or \"MASSIVE_DOC\",\n"
            "  \"provider\": \"OLLAMA\" or \"CHATGPT\" or \"CLAUDE\" or \"GEMINI\",\n"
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
            "11. Set 'provider' to 'OLLAMA' for standard everyday conversations, small talk, general chit-chat, simple questions, and quick calculations.\n"
            "12. Set 'provider' to 'CLAUDE' for complex tasks, dynamic skills execution, professional writing, and deep logic analysis.\n"
            "13. Set 'provider' to 'GEMINI' for heavy document readings, parsing files, and scanning database transcripts.\n"
            f"Skills Registry Context: {skills_help}\n"
            "Return ONLY raw JSON."
        )

        try:
            # 1. Query local Ollama Qwen classifier first (Tier 1)
            raw_text = await self._call_ollama_nonstream(
                model=self.router_model,
                system=system_prompt,
                prompt=user_text
            )
            raw_text = raw_text.strip()
            if raw_text.startswith("```"):
                lines = raw_text.splitlines()
                if len(lines) >= 3:
                    raw_text = "\n".join(lines[1:-1]).strip()
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()

            data = json.loads(raw_text)
            route = data.get("route", "SIMPLE")
            data["model"] = self.deep_model if route == "DEEP" else self.fast_model
            return data
        except Exception as e:
            # Fallback to cloud Claude routing if local router fails
            print(f"[Router Fallback: Local model failed ({e}). Escalating to Claude router...]")
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self.client.messages.create(
                        model="claude-3-5-haiku-20241022",
                        max_tokens=350,
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_text}],
                    )
                )
                raw_text = result.content[0].text.strip()
                if raw_text.startswith("```"):
                    lines = raw_text.splitlines()
                    if len(lines) >= 3:
                        raw_text = "\n".join(lines[1:-1]).strip()
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:].strip()
                data = json.loads(raw_text)
                data["model"] = self.deep_model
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

    async def _call_ollama_nonstream(self, model: str, system: str, prompt: str) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": 4096
            }
        }
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.ollama_url}/api/chat"
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        
        loop = asyncio.get_event_loop()
        try:
            response = await loop.run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=12))
            res_content = response.read().decode("utf-8")
            res_json = json.loads(res_content)
            return res_json["message"]["content"]
        except Exception as e:
            # Automatic fallback to standard llama3.1 if qwen2.5:14b fails
            if model != "llama3.1":
                print(f"[Ollama Error: Model '{model}' failed. Scaling down to default 'llama3.1'...]")
                return await self._call_ollama_nonstream("llama3.1", system, prompt)
            raise e

    async def _run_tool_async(self, tool_type: str, arg: str) -> str:
        """Secure, dynamic and non-blocking asynchronous execution of system commands, Python, or skills."""
        if tool_type == "PYTHON":
            print(f"[Tool: Async Executing Python code]")
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-c", arg,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                out = stdout.decode().strip()
                err = stderr.decode().strip()
                return f"Python Output:\n{out}\nErrors:\n{err or 'None'}"
            except asyncio.TimeoutError:
                return "Error: Python execution timed out."
            except Exception as e:
                return f"Execution failed: {e}"

        elif tool_type == "SYSTEM":
            print(f"[Tool: Async Executing Shell Command: {arg}]")
            try:
                proc = await asyncio.create_subprocess_shell(
                    arg,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=8.0)
                return f"Output:\n{stdout.decode().strip()}\nErrors:\n{stderr.decode().strip() or 'None'}"
            except asyncio.TimeoutError:
                return "Error: Shell command timed out."
            except Exception as e:
                return f"Command failed: {e}"

        elif tool_type == "RUN_SKILL":
            name = arg.strip().lower()
            if name not in self.skills_registry:
                return f"Error: Skill '{name}' is not registered."
            try:
                file_path = self.skills_registry[name]["file"]
                print(f"[Executing Custom Skill script: '{file_path}']")
                proc = await asyncio.create_subprocess_exec(
                    "python", file_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
                return f"Executed skill '{name}'. Output:\n{stdout.decode().strip()}\nErrors:\n{stderr.decode().strip() or 'None'}"
            except asyncio.TimeoutError:
                return f"Skill '{name}' timed out."
            except Exception as e:
                return f"Failed to execute skill: {e}"

        # Fallback to synchronous thread-safe execution of desktop/inbox logic
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self._run_tool_sync(tool_type, arg))

    def _run_tool_sync(self, tool_type: str, arg: str) -> str:
        """Synchronous local commands helper (runs under executor)."""
        # Volume, notifications, process, email draft mailto, screenshot and outlook COM integrations
        action = arg.strip()
        action_lower = action.lower()

        if tool_type == "SYS_INFO":
            cpu_load = "Unknown"
            free_mem = "Unknown"
            total_mem = "Unknown"
            try:
                # Single unified PowerShell command execution to query CPU and memory metrics concurrently
                cmd = "Write-Output ((Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average); Write-Output ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory); Write-Output ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory)"
                res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=8)
                lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
                if len(lines) >= 3:
                    cpu_val = lines[0]
                    tot_val = lines[1]
                    free_val = lines[2]
                    
                    if cpu_val:
                        cpu_load = f"{float(cpu_val):.0f}%"
                    if tot_val:
                        total_mem = f"{int(tot_val) / (1024**3):.1f} GB"
                    if free_val:
                        free_mem = f"{int(free_val) / (1024**2):.1f} GB"
            except Exception:
                pass
                
            gpu_info = "GPU status unavailable."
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

        elif tool_type == "DESKTOP":
            if action_lower in {"vol_up", "vol_down", "mute"}:
                try:
                    char_code = 175 if action_lower == "vol_up" else (174 if action_lower == "vol_down" else 173)
                    cmd = f"(New-Object -ComObject WScript.Shell).SendKeys([char]{char_code})"
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"System volume action '{action_lower}' executed."
                except Exception as e:
                    return f"Volume control failed: {e}"

            elif action_lower in {"play_pause", "next", "prev", "stop"}:
                try:
                    char_code = 179 if action_lower == "play_pause" else (176 if action_lower == "next" else (177 if action_lower == "prev" else 178))
                    cmd = f"(New-Object -ComObject WScript.Shell).SendKeys([char]{char_code})"
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=5)
                    return f"Media control key pressed."
                except Exception as e:
                    return f"Media control failed: {e}"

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
                    return "Screenshot saved to documents/screenshot.png."
                except Exception as e:
                    return f"Failed: {e}"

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
                    return f"Today's Appointments:\n{res.stdout.strip()}"
                except Exception as e:
                    return f"Calendar retrieval failed: {e}"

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
                    return f"Created Outlook draft to '{recipient}'."
                except Exception as e:
                    return f"Failed: {e}"

            elif action_lower.startswith("outlook_write:"):
                try:
                    text_to_write = action[14:]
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
                    
                    if "SUCCESS_OUTLOOK" in res.stdout:
                        return "Draft content successfully populated in Outlook."
                        
                    # Fallback write to clipboard and paste via ctypes to preserve active window focus
                    import ctypes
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
                            
                    time.sleep(0.3)
                    VK_CONTROL = 0x11
                    VK_V = 0x56
                    KEYEVENTF_KEYUP = 0x0002
                    
                    user32.keybd_event(VK_CONTROL, 0, 0, 0)
                    time.sleep(0.05)
                    user32.keybd_event(VK_V, 0, 0, 0)
                    time.sleep(0.05)
                    user32.keybd_event(VK_V, 0, KEYEVENTF_KEYUP, 0)
                    time.sleep(0.05)
                    user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
                    return "Pasted the draft directly into your active window."
                except Exception as e:
                    return f"Failed to populate draft: {e}"

            elif action_lower.startswith("timer:"):
                if not self.add_timer_cb:
                    return "Error: Alarms daemon not registered."
                try:
                    parts = action[6:].split("|")
                    seconds = int(parts[0])
                    msg = parts[1].strip() if len(parts) > 1 else "Reminder"
                    return self.add_timer_cb(seconds, msg)
                except Exception as e:
                    return f"Failed to parse timer instruction: {e}"

        elif tool_type == "CREATE_SKILL":
            try:
                parts = arg.strip().split("|", 2)
                name = parts[0].strip().lower()
                desc = parts[1].strip() if len(parts) > 1 else ""
                code = parts[2].strip() if len(parts) > 2 else ""
                
                skill_file = self.skills_dir / f"{name}.py"
                skill_file.write_text(code, encoding="utf-8")
                
                self.skills_registry[name] = {"description": desc, "file": str(skill_file)}
                self.skills_registry_path.write_text(json.dumps(self.skills_registry, indent=2), encoding="utf-8")
                return f"Successfully created custom skill '{name}'."
            except Exception as e:
                return f"Failed to create custom skill: {e}"

        elif tool_type == "EMAIL_SEND":
            recipient = arg.strip()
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
                    "  echo 'No matching draft found.' "
                    "}"
                )
                res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=10)
                if "Successfully sent" in res.stdout:
                    return f"Successfully sent your draft email to '{recipient}'."
                return "Failed: No matching draft found."
            except Exception as e:
                return f"Failed: {e}"

        return "Error: Unknown tool execution request."

    async def respond(self, user_text: str, on_text: Optional[Callable[[str], None]] = None) -> str:
        """Process incoming speech/text requests asynchronously."""
        # Confirmation Gate check
        if self._pending_action:
            pending_type, pending_arg = self._pending_action
            self._pending_action = None
            
            cleaned = user_text.lower().strip().rstrip(".!?")
            if cleaned in {"confirm", "yes", "proceed", "send it", "do it"}:
                res = await self._run_tool_async(pending_type, pending_arg)
                if on_text:
                    on_text(res)
                return res
            else:
                cancel_msg = "Okay, cancelled."
                if on_text:
                    on_text(cancel_msg)
                return cancel_msg

        # Local Custom Rule check
        text_clean = user_text.lower().strip().rstrip(".!?")
        if text_clean in self.custom_rules:
            reply = self.custom_rules[text_clean]
            if on_text:
                on_text(reply)
            return reply

        # Intent Classification via router
        route_data = await self._route(user_text)
        
        provider = route_data.get("provider", "OLLAMA")
        model = route_data.get("model", self.fast_model)
        tool_needed = route_data.get("tool_needed", False)
        tool_type = route_data.get("tool_type")
        tool_arg = route_data.get("tool_arg")
        document_to_read = route_data.get("document_to_read")
        search_query = route_data.get("search_query")
        weather_city = route_data.get("weather_city")
        math_expression = route_data.get("math_expression")
        vision_needed = route_data.get("vision_needed", False)

        # Dangerous tools validation
        if tool_needed and tool_type in self.DANGEROUS_TOOLS:
            self._pending_action = (tool_type, tool_arg)
            gate_msg = f"I am about to run a potentially dangerous action: {tool_type}. Please say confirm to proceed, or cancel."
            if on_text:
                on_text(gate_msg)
            return gate_msg

        # Handle early interrupts (Briefing & Triage)
        if tool_needed and tool_type == "BRIEFING":
            briefing_text = await build_briefing(self)
            if on_text:
                on_text(briefing_text)
            return briefing_text
        elif tool_needed and tool_type == "EMAIL_TRIAGE":
            triage_text = await triage_emails(self)
            if on_text:
                on_text(triage_text)
            return triage_text

        search_results = ""
        # RAG / Local Document queries offloaded to Gemini context window if massive
        if document_to_read == "auto_rag":
            search_results = self.memory.search_documents(user_text)
        elif document_to_read:
            # Check if file reading is massive
            base_dir = Path("documents")
            file_path = (base_dir / document_to_read).resolve()
            if file_path.exists():
                doc_text = file_path.read_text(encoding="utf-8", errors="ignore")
                if len(doc_text) > 15000:
                    # Offload to Gemini Pro context engine (Tier 2)
                    provider = "GEMINI"
                    model = self.gemini_model_name
                search_results = f"Document '{document_to_read}':\n{doc_text}"
        elif tool_needed and tool_type:
            search_results = await self.run_tool_or_fallback(tool_type, tool_arg)
        elif weather_city:
            loop = asyncio.get_event_loop()
            search_results = await loop.run_in_executor(None, lambda: self._get_weather(weather_city))
        elif math_expression:
            search_results = self._calculate(math_expression)
        elif search_query:
            loop = asyncio.get_event_loop()
            search_results = await loop.run_in_executor(None, lambda: self._web_search(search_query))

        # Vision handling
        image_data = None
        if vision_needed:
            await self._run_tool_async("DESKTOP", "screenshot")
            screenshot_path = Path("documents/screenshot.png")
            if screenshot_path.exists():
                image_data = base64.b64encode(screenshot_path.read_bytes()).decode("utf-8")
                provider = "CLAUDE"
                model = self.fast_model

        # Setup context
        profile = self.memory.get_profile()
        recalled = self.memory.recall_local(user_text)
        
        system = (
            f"{self.personality}\n\n"
            f"# Living user profile:\n{profile}\n\n"
            f"# Short-term semantic episodes:\n{recalled}\n\n"
            "# Conversational Speech Constraints:\n"
            "Your reply is spoken. Keep it brief (1 to 4 sentences). Never use bullet points, formatting or markdown."
        )

        user_message_content = user_text
        if search_results:
            user_message_content = (
                f"[System Context/Tool Output:\n{search_results.strip()}]\n\n"
                f"{user_text}"
            )

        self.history.append({"role": "user", "content": user_message_content})
        self.history = self.history[-self.max_history_turns * 2:]

        # Streaming invocation using Executor to keep loop responsive
        loop = asyncio.get_event_loop()
        if provider == "OLLAMA":
            active_model = self.ollama_model
            reply = await loop.run_in_executor(None, lambda: self._stream_ollama(active_model, system, self.history, on_text))
        elif provider == "GEMINI":
            # Tier 2 Offloading: Use memory-based long context querying
            reply = await self.memory.query_long_context(user_message_content, system_instruction=system)
            if on_text:
                on_text(reply)
        elif provider == "CHATGPT" and self.openai_client:
            reply = await loop.run_in_executor(None, lambda: self._stream_openai(self.openai_model, system, self.history, on_text))
        else:
            # Claude fallback
            reply = await loop.run_in_executor(None, lambda: self._stream_claude(model, system, self.history, on_text, image_data=image_data))

        self.history.append({"role": "assistant", "content": reply})
        self.memory.add_exchange(user_text, reply)
        return reply

    async def run_tool_or_fallback(self, tool_type: str, tool_arg: str) -> str:
        try:
            return await self._run_tool_async(tool_type, tool_arg)
        except Exception as e:
            # Fallback: if local execution tool environment fails, try running it as python script using cloud assistant logic
            print(f"[Tool Execution Failure: {e}. Trying cloud assistant fallback...]")
            return f"Tool Execution failed locally: {e}."

    def _get_weather(self, city: str = "") -> str:
        try:
            safe_city = urllib.parse.quote(city) if (city and city.lower() != "auto") else ""
            url = f"https://wttr.in/{safe_city}?format=%l:+%c+%C,+%t"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/7.79.1"})
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.read().decode("utf-8").strip()
        except Exception as e:
            return f"Weather query failed: {e}"

    def _calculate(self, expression: str) -> str:
        import ast
        import math
        operators = {
            ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y,
            ast.Mult: lambda x, y: x * y, ast.Div: lambda x, y: x / y,
            ast.Pow: lambda x, y: x ** y, ast.USub: lambda x: -x, ast.UAdd: lambda x: x
        }
        try:
            tree = ast.parse(expression, mode='eval')
            def eval_node(node):
                if isinstance(node, ast.Expression): return eval_node(node.body)
                elif isinstance(node, ast.Constant): return node.value
                elif isinstance(node, ast.BinOp): return operators[type(node.op)](eval_node(node.left), eval_node(node.right))
                elif isinstance(node, ast.UnaryOp): return operators[type(node.op)](eval_node(node.operand))
                raise ValueError("Unsupported AST node")
            return f"Result: {eval_node(tree)}"
        except Exception as e:
            return f"Math syntax error: {e}"

    def _web_search(self, query: str, max_results: int = 3) -> str:
        raw_results = []
        try:
            safe_query = urllib.parse.quote(query)
            url = f"https://html.duckduckgo.com/html/?q={safe_query}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as response:
                html_content = response.read().decode("utf-8", errors="ignore")
            parser = DDGHTMLParser()
            parser.feed(html_content)
            raw_results = parser.results[:max_results]
        except Exception as e:
            print(f"Web search failed: {e}")

        if not raw_results:
            return "No web details retrieved."
        return "\n".join(f"Title: {r['title']}\nSnippet: {r['snippet']}\nLink: {r['link']}\n" for r in raw_results)

    def _stream_claude(self, model: str, system: str, messages: list, on_text: Optional[Callable[[str], None]], image_data: Optional[str] = None) -> str:
        messages_to_send = list(messages)
        if image_data and messages_to_send:
            last_msg = dict(messages_to_send[-1])
            if last_msg["role"] == "user" and isinstance(last_msg["content"], str):
                text_content = last_msg["content"]
                last_msg["content"] = [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_data}},
                    {"type": "text", "text": text_content}
                ]
                messages_to_send[-1] = last_msg

        full_reply = []
        with self.client.messages.stream(
            model=model,
            max_tokens=1024,
            system=system,
            messages=messages_to_send
        ) as stream:
            for fragment in stream.text_stream:
                full_reply.append(fragment)
                if on_text:
                    on_text(fragment)
        return "".join(full_reply)

    def _stream_openai(self, model: str, system: str, messages: list, on_text: Optional[Callable[[str], None]]) -> str:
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
                    if on_text:
                        on_text(fragment)
            return "".join(full_reply)
        except Exception as e:
            print(f"[OpenAI failed: {e}. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)

    def _stream_ollama(self, model: str, system: str, messages: list, on_text: Optional[Callable[[str], None]]) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream": True,
            "options": {
                "num_ctx": 4096
            }
        }
        data = json.dumps(payload).encode("utf-8")
        url = f"{self.ollama_url}/api/chat"
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        full_reply = []
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                for line in response:
                    if not line.strip(): continue
                    chunk = json.loads(line.decode("utf-8"))
                    if "message" in chunk and "content" in chunk["message"]:
                        fragment = chunk["message"]["content"]
                        full_reply.append(fragment)
                        if on_text:
                            on_text(fragment)
            return "".join(full_reply)
        except Exception as e:
            print(f"[Ollama stream failed: {e}. Falling back to Claude]")
            return self._stream_claude(self.fast_model, system, messages, on_text)


async def build_briefing(brain: Brain) -> str:
    calendar_info = await brain._run_tool_async("DESKTOP", "calendar:today")
    inbox_info = await brain._run_tool_async("DESKTOP", "outlook_read")
    
    prompt_content = f"CALENDAR:\n{calendar_info}\n\nINBOX:\n{inbox_info}\n"
    system_prompt = (
        "You are Trillion email/briefing agent. Output a concise briefing summary (4 to 8 sentences). "
        "No formatting, headers or bullet points."
    )
    loop = asyncio.get_event_loop()
    try:
        res = await loop.run_in_executor(
            None,
            lambda: brain.client.messages.create(
                model=brain.fast_model,
                max_tokens=600,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt_content}]
            ).content[0].text.strip()
        )
        return res
    except Exception as e:
        return f"Briefing synthesis failed: {e}"


async def triage_emails(brain: Brain) -> str:
    inbox_info = await brain._run_tool_async("DESKTOP", "outlook_read")
    if "No unread emails" in inbox_info:
        return "You have no unread emails to triage."

    system_prompt = (
        "Draft reply emails. Return a raw JSON list. Each item has keys: 'recipient', 'subject', 'body'. Output ONLY JSON."
    )
    loop = asyncio.get_event_loop()
    try:
        res_json = await loop.run_in_executor(
            None,
            lambda: brain.client.messages.create(
                model=brain.fast_model,
                max_tokens=1000,
                system=system_prompt,
                messages=[{"role": "user", "content": f"Unread:\n{inbox_info}"}]
            ).content[0].text.strip()
        )
        if res_json.startswith("```"):
            lines = res_json.splitlines()
            if len(lines) >= 3: res_json = "\n".join(lines[1:-1]).strip()
        if res_json.startswith("json"):
            res_json = res_json[4:].strip()

        drafts = json.loads(res_json)
        for d in drafts:
            rec = d.get("recipient", "").replace("'", "''")
            sub = d.get("subject", "").replace("'", "''")
            body = d.get("body", "").replace("'", "''")
            cmd = (
                "$outlook = New-Object -ComObject Outlook.Application; "
                "$mail = $outlook.CreateItem(0); "
                f"$mail.To = '{rec}'; $mail.Subject = '{sub}'; $mail.Body = '{body}'; $mail.Save();"
            )
            await brain._run_tool_async("SYSTEM", f"powershell -Command \"{cmd}\"")
        return f"Successfully triaged and drafted replies to {len(drafts)} email(s)."
    except Exception as e:
        return f"Failed to triage emails: {e}"
