import asyncio
import yaml
from core.brain import Brain
from core.memory import Memory

async def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    memory = Memory(cfg)
    brain = Brain(cfg, memory)
    try:
        print("1. Sending first command...")
        reply1 = await brain.respond("run a system command echo hello")
        print("Reply 1:", reply1)
        
        print("\n2. Sending confirm...")
        reply2 = await brain.respond("confirm")
        print("Reply 2:", reply2)
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
