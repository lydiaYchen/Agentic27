"""Terminal entry point for Lab 2. Students implement the functions in agent.py."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

from openai import OpenAI
from lab_support import (
    CHALLENGES, FILE_TOOLS, PRACTICE_FILES, SHELL_TOOL, SYSTEM, WEB_TOOLS,
    new_workspace, save_run,
)

LAB = Path(__file__).resolve().parent
TASKS = {
    "greeting": "Say hello in one sentence.",
    "find": "Read notes.txt and report the delivery code.",
    "revenue": "Calculate total revenue from sales.csv and write only the number to total.txt. Check the file before answering.",
    "missing": "Read delivery_notes.txt. If it is missing, inspect the directory and find the file containing the delivery code. Report the code.",
    "copy": "Inspect the files in this directory. Find the delivery code in notes.txt. Write only that code to delivery.txt, then read the file to verify it.",
    "web": "Search the web for who created the Trafilatura Python library. Open one result to confirm, then write only the name to answer.txt.",
}


def load_exercises(solution=False):
    path = LAB / ("agent_solved.py" if solution else "agent.py")
    if not path.exists():
        raise FileNotFoundError(f"Exercise file not found: {path}")
    spec = importlib.util.spec_from_file_location("lab2_exercises", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_ask(client, model, tools, record):
    """One model request; the exercise functions decide when to call again."""
    def ask(messages):
        completion = client.chat.completions.create(
            model=model, messages=messages, tools=tools,
            tool_choice="auto", parallel_tool_calls=False,
            temperature=0, max_tokens=512,
        )
        choice = completion.choices[0]
        message = choice.message.model_dump(exclude_none=True)
        record("assistant", {"message": message, "finish_reason": choice.finish_reason})
        return message, choice.finish_reason
    return ask


def one_step(task, ask, execute, workspace):
    """Exercise 1: execute the first calls, then inspect the next model response."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    message, reason = ask(messages)
    messages.append(message)
    if reason == "length":
        return {"status": "truncated", "answer": None, "messages": messages, "model_calls": 1}
    calls = message.get("tool_calls") or []
    for call in calls:
        messages.append({"role": "tool", "tool_call_id": call["id"],
                         "content": json.dumps(execute(call, workspace))})
    if calls:
        message, reason = ask(messages)
        messages.append(message)
    # Further calls, if proposed, are displayed but left unexecuted.
    return {"status": "one_step", "answer": None, "messages": messages,
            "model_calls": 2 if calls else 1}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", choices=["shell", "files", "web"],
                        help="Tools available to the agent: shell, files, or files plus web search (default: shell)")
    parser.add_argument("--steer", action="store_true", help="Pause before actions for user input")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--task", help="Instruction to give the agent")
    tasks.add_argument("--task-id", choices=TASKS, help="Use one of the notebook's tasks")
    tasks.add_argument("--challenge", type=int, choices=CHALLENGES, help="Run a pair challenge with file tools")
    parser.add_argument("--smoke-test", action="store_true", help="Request pwd without executing it")
    parser.add_argument("--one-step", action="store_true", help="Execute the first calls using Exercise 1")
    parser.add_argument("--solution", action="store_true", help="Use the local instructor implementation")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="lab2-lfm3")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, help="Parent directory for saved runs")
    parser.add_argument("--workspace", type=Path, help="Use an existing practice folder instead of the supplied files")
    args = parser.parse_args(argv)
    files = PRACTICE_FILES
    if args.challenge:
        if args.steer or args.workspace or args.one_step or args.smoke_test or args.tools not in (None, "files"):
            parser.error("Challenges use fresh files and the full loop without steering")
        args.tools = "files"
        args.task, files = CHALLENGES[args.challenge]
        print(f"Challenge {args.challenge}: {args.task}")
    args.tools = args.tools or "shell"
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.one_step and args.smoke_test:
        parser.error("Choose either --one-step or --smoke-test")
    if (args.one_step or args.smoke_test) and (args.tools != "shell" or args.steer):
        parser.error("The introductory checks use shell tools without steering")
    if not args.smoke_test and not (args.task or args.task_id):
        parser.error("Provide --task, --task-id or --challenge")
    if args.workspace is not None:
        args.workspace = args.workspace.expanduser().resolve()
        if not args.workspace.is_dir():
            parser.error("--workspace must name an existing directory")
    agent = load_exercises(args.solution)
    parent = args.output_dir or LAB / "outputs" / ("instructor" if args.solution else "student")
    if args.workspace is None:
        workspace = new_workspace(parent, files)
        run_directory = workspace
    else:
        parent.mkdir(parents=True, exist_ok=True)
        run_directory = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
        workspace = args.workspace
    print(f"Workspace: {workspace}", flush=True)
    print(f"Trace: {run_directory / 'trace.json'}", flush=True)

    def record(kind, data):
        event = {"kind": kind, **data}
        with (run_directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
        if args.smoke_test:
            print(json.dumps(event, indent=2), flush=True)
        elif kind == "assistant":
            message = data["message"]
            if message.get("content"):
                print("Assistant:", message["content"], flush=True)
            for call in message.get("tool_calls") or []:
                print(f"Tool call {call['id']}: {call['function']['name']} {call['function']['arguments']}", flush=True)
        elif kind == "tool":
            print("Observation:", json.dumps(data["observation"], indent=2), flush=True)
        elif kind == "error":
            print("Error:", data["message"], flush=True)

    if args.tools == "shell" or args.smoke_test:
        schemas = [SHELL_TOOL]
    else:
        schemas = FILE_TOOLS + (WEB_TOOLS if args.tools == "web" else [])
    registry = {schema["function"]["name"]: {
        "schema": schema, "function": getattr(agent, schema["function"]["name"])
    } for schema in schemas}
    client = OpenAI(base_url=args.base_url, api_key="local-not-used", timeout=120, max_retries=0)
    ask = make_ask(client, args.model, schemas, record)
    config = {"model": args.model, "base_url": args.base_url, "temperature": 0,
              "max_tokens": 512, "max_steps": args.max_steps, "workspace": str(workspace),
              "tool_interface": args.tools, "tools": schemas, "steering": args.steer}
    try:
        if args.smoke_test:
            print("Server models:", [m.id for m in client.models.list().data])
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": "Use shell to run pwd. Tell me the directory."}]
            message, reason = ask(messages)
            messages.append(message)
            passed = reason != "length" and bool(message.get("tool_calls"))
            save_run(run_directory / "trace.json", {
                "status": "smoke_passed" if passed else "smoke_failed", "answer": None,
                "messages": messages, "model_calls": 1}, config)
            if not passed:
                raise RuntimeError("No complete structured tool call. Check the server/template before executing tools.")
            print("Structured call received. No command was executed.")
            return 0

        def execute(call, directory):
            if args.tools == "shell":
                execute_fn = agent.execute_call
            else:
                execute_fn = lambda c, w: agent.execute_call(c, w, registry=registry)
            observation = (execute_fn(call, directory) if args.one_step else
                           agent.execute_with_feedback(call, directory, execute_fn))
            record("tool", {"tool_call_id": call["id"], "observation": observation})
            return observation

        def steer(message):
            direction = input("Enter = continue | correction = redirect | /stop = stop: ")
            record("steering", {"text": direction, "pending_call_ids": [c["id"] for c in message["tool_calls"]]})
            return direction

        task = args.task or TASKS[args.task_id]
        if args.one_step:
            result = one_step(task, ask, execute, workspace)
        else:
            result = agent.agent_loop(task, ask, execute, workspace,
                                      max_steps=args.max_steps, steer_fn=steer if args.steer else None)
        save_run(run_directory / "trace.json", result, config)
        print("Status:", result["status"])
        print("Answer:", result["answer"])
        if args.challenge:
            output = workspace / "answer.txt"
            print("answer.txt:", output.read_text(encoding="utf-8") if output.is_file() else "(missing)")
        observations = [json.loads(m["content"]) for m in result["messages"] if m["role"] == "tool"]
        executed = [o for o in observations if not o.get("cancelled")]
        failed = [o for o in executed if "error" in o or o.get("returncode", 0) != 0]
        print("Model requests:", result["model_calls"])
        print("Tool calls:", len(executed), "Failed tool calls:", len(failed))
        print("Trace:", run_directory / "trace.json")
        return 0
    except Exception as exc:
        record("error", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
