"""Replay a recorded Lab 2 run. No server, tools or network required."""
import argparse
import json
from pathlib import Path

from recorder import record
from report import finish


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.parse_args()
    run = json.loads(Path("session.json").read_text())
    for event in run["events"]:
        record(event)
    finish(run["answer"])


if __name__ == "__main__":
    main()
