import json
from pathlib import Path


def finish(answer):
    trace = {"answer": answer}
    Path("trace.json").write_text(json.dumps(trace))
    print("Answer:", answer)
