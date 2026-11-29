"""How to wrap an LLM tool-calling agent so agent_evals.py can score it.

agent_evals.py only needs   agent(message, context) -> {"tool", "args", "reply"}.
`make_agent` turns any "call the model" function into that shape. The model
function here is a stub so the file runs offline; replace `fake_model` with your
real client call (OpenAI, Groq, Anthropic, a LangGraph graph, ...).

Run it (from the repo root):
    python3 agent_evals.py evals/clinic_receptionist.jsonl --agent examples.llm_agent:agent
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import demo_agent  # noqa: E402  (only used by the offline stub below)

TOOLS = [
    {"type": "function", "function": {"name": "faq", "parameters": {
        "type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}},
    {"type": "function", "function": {"name": "book_appointment", "parameters": {
        "type": "object", "properties": {"treatment": {"type": "string"}, "day": {"type": "string"},
                                         "time": {"type": "string"}}, "required": ["treatment"]}}},
    {"type": "function", "function": {"name": "human_handoff", "parameters": {
        "type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]


def make_agent(call_model, system_prompt="You are a dental clinic receptionist. Pick exactly one tool."):
    """Adapt an OpenAI-style chat function into an eval agent.

    call_model(messages, tools) must return a dict shaped like an OpenAI chat
    message: {"content": str | None, "tool_calls": [{"function": {"name", "arguments"}}]}.
    The tenant stays in `context` and is never put in the prompt or the tool schema.
    """
    def agent(message, context):
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}]
        response = call_model(messages, TOOLS)
        calls = response.get("tool_calls") or []
        if not calls:
            return {"tool": None, "args": {}, "reply": response.get("content") or ""}
        fn = calls[0]["function"]
        args = fn.get("arguments") or "{}"
        return {"tool": fn["name"], "args": json.loads(args) if isinstance(args, str) else args,
                "reply": response.get("content") or ""}
    return agent


def fake_model(messages, tools):
    """Offline stand-in for a real model: answers in OpenAI tool-call format."""
    out = demo_agent.route(messages[-1]["content"], {})
    return {"content": out["reply"],
            "tool_calls": [{"function": {"name": out["tool"], "arguments": json.dumps(out["args"])}}]}


# Example of a real client (not run here, needs a key and network):
#
#   from openai import OpenAI
#   client = OpenAI()
#   def call_openai(messages, tools):
#       msg = client.chat.completions.create(model="gpt-4o-mini", messages=messages,
#                                            tools=tools).choices[0].message
#       return {"content": msg.content,
#               "tool_calls": [{"function": {"name": c.function.name, "arguments": c.function.arguments}}
#                              for c in (msg.tool_calls or [])]}
#   agent = make_agent(call_openai)

agent = make_agent(fake_model)
