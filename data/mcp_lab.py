"""
Provided helpers for Worksheet 5.2: a LangChain chat model on Vertex AI, a connection to an MCP server
from a notebook, a list of the skills you have written, and a way to run an agent over the alert queue
with caching and prepared answers.

Authentication is the same as Day 4: Application Default Credentials, so nothing to do inside Vertex AI
Workbench. Agent runs are cached on disk, so re-running a cell costs nothing. With USE_PREPARED the
reference runs shipped with the lab are returned instead of calling any model.
"""
import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import re
import sys


import llm_client
from triage_scoring import parse_json_reply

RECURSION_LIMIT = 30          # max agent steps (model calls + tool calls) per alert
MAX_OUTPUT_TOKENS = 4096
_RETRIES = 3

RECORDED = {}
USAGE = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "tool_calls": 0}
_CFG = {"use_prepared": False, "prepared": {}, "cache_dir": None, "skills_dir": "skills"}
_FINGERPRINTS = {}


class PreparedAgent:
    """Stands in for an agent when USE_PREPARED is on: run_agent() returns the recorded reference run."""
    name = "prepared"


def configure(use_prepared, prepared_path, cache_dir, skills_dir="skills"):
    """Turn prepared answers on or off, and set where agent runs are cached and where skills live.

    The cache key includes every file under skills_dir, so editing a skill re-runs the agents that use it.
    """
    _CFG.update(use_prepared=bool(use_prepared), prepared={}, cache_dir=cache_dir or None, skills_dir=skills_dir)
    if use_prepared:
        if not prepared_path or not os.path.exists(prepared_path):
            raise llm_client.LLMError(f"USE_PREPARED is on but {prepared_path!r} was not found. "
                                      "Ask your instructor for the prepared agent runs.")
        with open(prepared_path) as f:
            _CFG["prepared"] = json.load(f)


def default_project():
    """The GCP project of your credentials (in Workbench, the project the instance runs in), or None."""
    try:
        import google.auth
        return google.auth.default()[1]
    except Exception:  # noqa: BLE001 - no credentials is reported later, by preflight
        return None


# ------------------------------------------------------------------------------------- models

AGENT_PREFERENCE = ("claude-vertex", "gemini", "claude-api")


def pick_agent_model(preflight_table):
    """Choose the model for agents from llm_client.preflight()'s table: Claude if it answered, else Gemini.

    Preflight tries Gemini first because that suits Day 4's single prompts. Agents lean harder on choosing
    tools well, so Claude is preferred here. Sets llm_client.PROVIDER / MODEL and returns them.
    """
    ok = preflight_table[preflight_table.ok == True]  # noqa: E712 - the column also holds None
    for provider in AGENT_PREFERENCE:
        rows = ok[ok.provider == provider]
        if len(rows):
            llm_client.PROVIDER, llm_client.MODEL = provider, rows.model.iloc[0]
            break
    return llm_client.PROVIDER, llm_client.MODEL


def chat_model(provider, model, project_id, region, temperature=0.0):
    """A LangChain chat model for the provider and model that llm_client.preflight() selected."""
    if _CFG["use_prepared"] or provider is None:
        return None
    if provider == "claude-vertex":
        from langchain_google_vertexai.model_garden import ChatAnthropicVertex
        return ChatAnthropicVertex(model_name=model, project=project_id, location=region,
                                   temperature=temperature, max_output_tokens=MAX_OUTPUT_TOKENS)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, vertexai=True, project=project_id, location=region,
                                      temperature=temperature, max_output_tokens=MAX_OUTPUT_TOKENS)
    if provider == "claude-api":  # instructor-only development backend (TRIAGE_DEV_BACKEND=claude-api)
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=temperature, max_tokens=MAX_OUTPUT_TOKENS)
    raise ValueError(f"Unknown provider {provider!r}")


def make_agent(model, tools, system_prompt):
    """create_agent(model, tools, system_prompt=...), remembered so its runs are cached separately."""
    if _CFG["use_prepared"]:
        return PreparedAgent()
    from langchain.agents import create_agent
    agent = create_agent(model, tools, system_prompt=system_prompt)
    spec = [system_prompt, getattr(model, "model_name", None) or getattr(model, "model", None)]
    spec += sorted(f"{t.name}: {t.description} {json.dumps(t.args, sort_keys=True)}" for t in tools)
    _FINGERPRINTS[id(agent)] = hashlib.sha256(json.dumps(spec, default=str).encode()).hexdigest()[:16]
    return agent


def describe_tools(tools):
    """Print what the model is told about each tool: its name, arguments and description. Nothing else."""
    for t in tools:
        args = ", ".join(f"{k}: {v.get('type', '?')}" for k, v in t.args.items())
        print(f"{t.name}({args})\n    " + "\n    ".join(inspect.cleandoc(t.description).splitlines()) + "\n")


# ---------------------------------------------------------------------------------------- MCP

def mcp_connection(server_script, data_home):
    """The stdio connection for MultiServerMCPClient: run the server with this kernel's Python."""
    return {"transport": "stdio", "command": sys.executable,
            "args": [os.path.abspath(server_script), os.path.abspath(data_home)],
            "cwd": os.path.dirname(os.path.abspath(server_script))}


@contextlib.asynccontextmanager
async def connect(server_script, data_home):
    """Start an MCP server and open a client session to it: `async with connect(...) as session:`.

    The server's own error output goes to <server_script>.log, which is printed if the server fails.
    """
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    conn = mcp_connection(server_script, data_home)
    params = StdioServerParameters(command=conn["command"], args=conn["args"], cwd=conn["cwd"])
    log_path = os.path.abspath(server_script) + ".log"
    with open(log_path, "w") as errlog:
        try:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
        except Exception:
            errlog.flush()
            with open(log_path) as f:
                tail = f.read()[-2000:]
            if tail.strip():
                print(f"--- server error output ({log_path}) ---\n{tail}")
            raise


async def load_mcp_tools(servers):
    """LangChain tools from one or more MCP servers: {name: mcp_connection(...)}."""
    from langchain_mcp_adapters.client import MultiServerMCPClient
    return await MultiServerMCPClient(servers).get_tools()


# ------------------------------------------------------------------------------------- skills

def skill_index(skills_dir):
    """One line per skill, '- name: description', read from each SKILL.md's frontmatter."""
    lines = []
    for name in sorted(os.listdir(skills_dir)) if os.path.isdir(skills_dir) else []:
        path = os.path.join(skills_dir, name, "SKILL.md")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            m = re.match(r"^---\s*\n(.*?)\n---", f.read(), re.S)
        meta = dict(re.findall(r"^(\w+):\s*(.+)$", m.group(1), re.M)) if m else {}
        lines.append(f"- {meta.get('name', name)}: {meta.get('description', '(no description)')}")
    return "\n".join(lines) or "(no skills found)"


# ---------------------------------------------------------------------------------- run agents

def _skills_hash():
    h = hashlib.sha256()
    root = _CFG["skills_dir"]
    for dirpath, _, files in sorted(os.walk(root)) if root and os.path.isdir(root) else []:
        for name in sorted(files):
            with open(os.path.join(dirpath, name), "rb") as f:
                h.update(name.encode() + f.read())
    return h.hexdigest()[:16]


def _content_text(content):
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content or [])


def _summarise_run(messages):
    calls, n_model, n_in, n_out = [], 0, 0, 0
    for m in messages:
        if m.type == "ai":
            n_model += 1
            u = getattr(m, "usage_metadata", None) or {}
            n_in += u.get("input_tokens", 0)
            n_out += u.get("output_tokens", 0)
            calls += [{"name": c["name"], "args": c["args"]} for c in (m.tool_calls or [])]
    reply = _content_text(messages[-1].content) if messages else ""
    return {"reply": reply, "parsed": parse_json_reply(reply), "tool_calls": calls,
            "model_calls": n_model, "input_tokens": n_in, "output_tokens": n_out}


async def run_agent(agent, prompt, key=None, use_cache=True):
    """Run the agent on one prompt. Returns reply, parsed JSON, the tool calls made, and token counts."""
    if _CFG["use_prepared"]:
        if key is None or key not in _CFG["prepared"]:
            raise llm_client.LLMError(f"No prepared run for {key!r}. This step needs a live model.")
        return _CFG["prepared"][key]

    fp = _FINGERPRINTS.get(id(agent), "unknown")
    path = None
    if _CFG["cache_dir"]:
        h = hashlib.sha256(json.dumps([fp, _skills_hash(), prompt]).encode()).hexdigest()[:24]
        path = os.path.join(_CFG["cache_dir"], f"agent_{h}.json")
    if use_cache and path and os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    else:
        for attempt in range(_RETRIES + 1):
            try:
                out = await agent.ainvoke({"messages": [{"role": "user", "content": prompt}]},
                                          config={"recursion_limit": RECURSION_LIMIT})
                break
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ == "GraphRecursionError":
                    raise llm_client.LLMError(f"The agent took more than {RECURSION_LIMIT} steps.") from e
                if attempt == _RETRIES or not llm_client._is_transient(e):
                    raise llm_client.LLMError(llm_client.explain(e, llm_client.PROVIDER)) from e
                await asyncio.sleep(2.0 * 2 ** attempt)
        result = _summarise_run(out["messages"])
        USAGE["model_calls"] += result["model_calls"]
        USAGE["tool_calls"] += len(result["tool_calls"])
        USAGE["input_tokens"] += result["input_tokens"]
        USAGE["output_tokens"] += result["output_tokens"]
        if path:
            os.makedirs(_CFG["cache_dir"], exist_ok=True)
            with open(path, "w") as f:
                json.dump(result, f)
    if key is not None:
        RECORDED[key] = result
    return result


async def run_over_queue(agent, queue, make_prompt, version):
    """Run the agent once per alert. Returns {(user, date): run}; failures become 'error'."""
    runs = {}
    for user, date in zip(queue.user, queue.date):
        try:
            runs[(user, date)] = await run_agent(agent, make_prompt(user, date), key=f"{version}/{user}/{date}")
        except llm_client.LLMError as e:
            print(f"  {user} {date}: {e}")
            runs[(user, date)] = "error"
    return runs


def replies(runs):
    """{(user, date): parsed reply} from run_over_queue(), ready for triage_scoring.score()."""
    return {k: (r.get("parsed") or {"label": None}) if isinstance(r, dict) else r for k, r in runs.items()}


def show_trace(run):
    """Print the tools an agent run called, in order, and its final reply."""
    for i, c in enumerate(run["tool_calls"], 1):
        print(f"  {i}. {c['name']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items())})")
    if not run["tool_calls"]:
        print("  (no tool calls)")
    print(f"\n{run['model_calls']} model calls, {run['input_tokens']:,} input tokens\n")
    print(run["reply"])


def usage_summary():
    return (f"{USAGE['model_calls']} model calls, {USAGE['tool_calls']} tool calls, "
            f"{USAGE['input_tokens']:,} input tokens, {USAGE['output_tokens']:,} output tokens "
            "(cached and prepared runs are free)")


def save_prepared(path):
    """Write every keyed run from this session to a JSON file (instructors use this to build the fallback)."""
    if not (os.environ.get("TRIAGE_INSTRUCTOR") or os.environ.get("TRIAGE_DEV_BACKEND")):
        raise llm_client.LLMError("save_prepared is for instructors: set TRIAGE_INSTRUCTOR=1 to rebuild "
                                  "the reference runs.")
    with open(path, "w") as f:
        json.dump(RECORDED, f, indent=1, sort_keys=True)
    print(f"saved {len(RECORDED)} runs to {path}")
