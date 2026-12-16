"""Pytest configuration ensuring Windows SelectorEventLoop compatibility for psycopg async."""

import asyncio
import os
import sys

# Tests never call a real model or download embedding models, whatever .env says.
os.environ["DEMO_MODE"] = "true"
os.environ["USE_HASH_EMBEDDER"] = "true"

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
