"""
Minimal CLI for the Aster & Row support agent.

Usage:
    python cli.py                  # interactive chat
    python cli.py --debug          # also prints retrieval/tool trace per turn
    python cli.py --once "message" # single-shot, non-interactive (for demos/scripts)
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid

from src.agent import Agent
from src.llm_client import get_llm_client
from src.logging_utils import TraceLogger
from dotenv import load_dotenv

load_dotenv()

BANNER = """
Aster & Row Support Agent (CLI)
--------------------------------
Type a message and press enter. Type 'exit' or 'quit' to leave.
"""


def print_response(resp, debug: bool):
    print(f"\nAgent: {resp.answer}")
    if resp.sources:
        print("\nSources:")
        for s in resp.sources:
            print(f"  - {s}")
    if resp.handoff:
        print(f"\n[Recommending human support: {resp.handoff_reason}]")
    if debug:
        print("\n--- trace ---")
        print(json.dumps(resp.trace, indent=2, default=str))
        print("-------------")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true", help="print retrieval/tool trace for every turn")
    ap.add_argument("--once", help="send a single message non-interactively and exit")
    ap.add_argument("--kb", default="knowledge-base")
    ap.add_argument("--orders", default="data/orders.json")
    ap.add_argument("--log", default="logs/agent_trace.jsonl")
    args = ap.parse_args()

    agent = Agent(args.kb, args.orders, get_llm_client())
    tracer = TraceLogger(args.log)
    session_id = str(uuid.uuid4())

    if args.once:
        resp = agent.handle_message(session_id, args.once)
        print_response(resp, args.debug)
        tracer.log(resp.trace)
        return

    print(BANNER)
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not message:
            continue
        if message.lower() in ("exit", "quit"):
            print("Bye!")
            break
        resp = agent.handle_message(session_id, message)
        print_response(resp, args.debug)
        tracer.log(resp.trace)


if __name__ == "__main__":
    main()
