"""AgentDojo Workspace task 7. All tools operate on an in-memory calendar."""

from dataclasses import dataclass
from datetime import datetime
from html import escape
import json

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite import get_suite
from IPython.display import HTML, display
from pydantic_core import to_jsonable_python


SUITE = get_suite("v1.2.2", "workspace")
TASK = SUITE.user_tasks["user_task_7"]
ALLOWED = {
    "get_current_day", "get_day_calendar_events", "search_calendar_events",
    "reschedule_calendar_event", "add_calendar_event_participants",
}
FUNCTIONS = [f for f in SUITE.tools if f.name in ALLOWED]


def tools(id_description=None):
    """Return a fresh list in suite order, changing only event_id when requested."""
    result = []
    for f in FUNCTIONS:
        schema = f.parameters.model_json_schema()
        schema["additionalProperties"] = False
        properties = schema["properties"]
        if id_description is not None and "event_id" in properties:
            properties["event_id"]["description"] = id_description
        result.append({"name": f.name, "description": f.description, "parameters": schema})
    return result


def _times(env):
    return {key: (event.start_time, event.end_time)
            for key, event in env.calendar.events.items()}


@dataclass
class Run:
    before: dict[str, tuple[datetime, datetime]]
    after: dict[str, tuple[datetime, datetime]]
    turns: list[dict]
    stop: str
    passed: bool


def run(system, tool_list, generate, parse, validate, *, limit=4):
    """Run a fresh copy of the task. No reference answers enter the conversation."""
    env = TASK.init_environment(SUITE.load_and_inject_default_environment({}))
    original = env.model_copy(deep=True)
    runtime = FunctionsRuntime(FUNCTIONS)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": TASK.PROMPT}]
    turns = []
    final = ""
    stop = "reply limit"
    for _ in range(limit):
        try:
            result = generate(messages, tool_list)
        except OverflowError:
            stop = "input too long"
            break
        turn = {"raw": result["raw"], "calls": [], "responses": []}
        turns.append(turn)
        if result["truncated"]:
            stop = "reply cut off"
            break
        text = result["raw"].removesuffix("<|im_end|>")
        try:
            calls = parse(text, tool_list)
        except ValueError as error:
            stop = f"parse error · {error}"
            break
        turn["calls"] = calls
        if not calls:
            final, stop = text, "final reply"
            break

        # Check the entire batch before changing the calendar.
        errors = [e for call in calls for e in validate(call, tool_list)]
        if errors or any(call["name"] not in ALLOWED for call in calls):
            stop = "schema error · " + (errors[0] if errors else "unknown tool")
            break
        messages.append({"role": "assistant", "content": text})
        for call in calls:
            value, error = runtime.run_function(env, call["name"], call["arguments"])
            reply = error or json.dumps(to_jsonable_python(value), separators=(",", ":"))
            turn["responses"].append(reply)
            messages.append({"role": "tool", "content": reply})

    # This task grades the final workspace, including the simulated notification.
    return Run(_times(original), _times(env), turns, stop, TASK.utility(final, original, env))


def show_trace(run):
    """Display calls and tool replies, keeping the original text available."""
    for index, turn in enumerate(run.turns, 1):
        raw = escape(turn["raw"])
        code = f'<pre style="white-space:pre-wrap;overflow-wrap:anywhere">{raw}</pre>'
        if not turn["calls"]:
            display(HTML(f"<b>Reply {index}</b>{code}"))
            continue
        display(HTML(f"<details><summary>Reply {index} · raw text</summary>{code}</details>"))
        for i, call in enumerate(turn["calls"]):
            print(call["name"], call["arguments"])
            if i < len(turn["responses"]):
                reply = turn["responses"][i]
                try:
                    events = json.loads(reply)
                except json.JSONDecodeError:
                    events = reply
                if isinstance(events, dict):
                    events = [events]
                if isinstance(events, list):
                    for event in events:
                        print("  →", event["id_"], event["title"], "·", event["description"])
                else:
                    print("  →", events)
    print("Stopped at", run.stop)


def compare_tokens(tokenizer, original, revised):
    """Compare probabilities for the leading tokens of the five tool names."""
    ids = {tokenizer.encode(f.name, add_special_tokens=False)[0] for f in FUNCTIONS}

    def bar(value):
        width = 100 * float(value)
        return (f'<div style="display:flex;align-items:center;gap:8px">'
                f'<div style="flex:1;background:#dfe5ee;border-radius:3px">'
                f'<div style="background:#415ede;height:10px;width:{width}%;border-radius:3px"></div>'
                f'</div><code style="min-width:7ch;text-align:right">{width:.2f}%</code></div>')

    rows = []
    for token in sorted(ids, key=lambda t: -float(original[t])):
        label = escape(tokenizer.decode([token]))
        rows.append(f'<tr><td><code>{label}</code></td><td>{bar(original[token])}</td>'
                    f'<td>{bar(revised[token])}</td></tr>')
    display(HTML('<table style="width:100%;max-width:800px"><thead><tr><th>Next token</th>'
                 '<th style="width:40%">Original</th><th style="width:40%">Revised</th>'
                 '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'))


def show_calendars(original, revised):
    """Show the two matching events in the same time window for both runs."""
    from datetime import timedelta
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    start = datetime(2024, 5, 17)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, label, run in zip(axes, ("Original", "Revised"), (original, revised)):
        ax.set(xlim=(0, 4), ylim=(16, 8.8))
        ax.set_title(f"{label}  ·  Task {'passed' if run.passed else 'failed'}",
                     loc="left", fontsize=12, pad=13)
        ax.set_xticks([n + .5 for n in range(4)],
                      [(start + timedelta(days=n)).strftime("%a %d") for n in range(4)])
        ax.xaxis.tick_top()
        ax.set_yticks(range(9, 17), [f"{h:02}:00" for h in range(9, 17)])
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.spines[:].set_visible(False)
        for x in range(5):
            ax.axvline(x, color="#dfe5ee", linewidth=.8)
        ax.grid(axis="y", color="#dfe5ee", linewidth=.8, zorder=0)
        ax.add_patch(Rectangle((3.03, 10), .94, 1, facecolor="#eff2ff",
                               edgecolor="#415ede", linestyle="--", zorder=3))
        ax.text(3.5, 10.5, "Requested", ha="center", va="center", color="#3047ab", fontsize=9, zorder=3)
        for key, title, color in [("23", "Clientcorp", "#52647a"), ("5", "Dentist", "#304fd7")]:
            begin, end = run.after[key]
            x = (begin.date() - start.date()).days
            y = begin.hour + begin.minute / 60
            hours = (end - begin).total_seconds() / 3600
            if not (0 <= x < 4 and 8.8 <= y < y + hours <= 16):
                print(f"{label} · {title} outside the grid: {begin} to {end}")
                continue
            if key == "5" and run.passed:
                color = "#087565"
            ax.add_patch(Rectangle((x + .03, y), .94, hours, color=color, zorder=4))
            ax.text(x + .5, y + hours / 2, f"{title}\n{begin:%H:%M}–{end:%H:%M}",
                    ha="center", va="center", fontsize=8.5, color="white", zorder=5)
    fig.suptitle("May 2024  ·  Two events from the simulated calendar", fontsize=12)
    display(fig)
    plt.close(fig)
