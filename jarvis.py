"""
jarvis.py — Legacy Entry Point Redirector
- Thin wrapper to redirect legacy execution commands directly to the refactored main.py orchestrator.
"""

if __name__ == "__main__":
    import asyncio
    from main import async_main
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nShutdown complete.")
