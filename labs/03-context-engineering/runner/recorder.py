import json


def record(event):
    with open("events.jsonl", "a") as log:
        print(json.dumps(event), file=log)
    print(event["text"])
