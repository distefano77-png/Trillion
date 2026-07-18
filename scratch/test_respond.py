import asyncio
import yaml
from core.brain import Brain
from core.memory import Memory

async def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    memory = Memory(cfg)
    brain = Brain(cfg, memory)
    print("Testing respond() for query: 'what is my CPU temperature?'")
    try:
        reply = await brain.respond("what is my CPU temperature?")
        print("Reply result:", reply)
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
