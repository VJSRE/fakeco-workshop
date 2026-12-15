"""The spans of an agent run, as the OpenTelemetry GenAI semantic conventions name them: invoke_agent, chat and execute_tool. No database, no
network, no waits."""
import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from fakeco import config, faults, telemetry
from fakeco.agents import loop, tools
from fakeco.agents.loop import ToolResult
from fakeco.model import jd

BASE = {"gen_ai.conversation.id": "conv-spans", "gen_ai.provider.name": "anthropic", "app.customer.id": "CUS-0007", "app.customer.name": "Test Customer"}
ASSETS = [{"asset_id": f"AST-{i:06d}", "symbol": f"SYM{i}", "name": f"Symbol {i} Holdings"} for i in range(3)]
QUESTION = "Value every asset in account ACC-0007."


async def fake_backend(name, args):
    """What portfolio-service answers, for three assets."""
    if name == "list_assets":
        r = {"account_id": args["account_id"], "assets": ASSETS}
    elif name == "get_asset_valuation":
        r = {"asset_id": args["asset_id"], "quantity": 10, "price": 5.0, "market_value": 50.0}
    else:
        raise KeyError(name)
    return ToolResult(jd(r), data=r)


@pytest.fixture
def spans(monkeypatch):
    exporter, tp = InMemorySpanExporter(), TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", lambda: tp.get_tracer("test"))
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")
    monkeypatch.delenv("FAKECO_AGENT_MODELS", raising=False)
    monkeypatch.setattr(tools, "backend", fake_backend)

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)
    return exporter


def valuation_run():
    return asyncio.run(loop.run(tools.specialist("portfolio-specialist"), [{"role": "user", "content": QUESTION}], BASE))


def by_operation(exporter):
    out = {"invoke_agent": [], "chat": [], "execute_tool": []}
    for s in exporter.get_finished_spans():
        if s.attributes.get("gen_ai.operation.name") in out:
            out[s.attributes["gen_ai.operation.name"]].append(s)
    return out


def test_a_run_is_one_agent_span_with_its_model_and_tool_calls_under_it(spans):
    res = valuation_run()
    assert res.outcome == "ok"
    ops = by_operation(spans)
    [agent] = ops["invoke_agent"]
    assert agent.name == "invoke_agent PortfolioSpecialist" and agent.context.span_id == res.span_context.span_id
    assert agent.attributes["app.agent.outcome"] == "ok" and "error.type" not in agent.attributes
    assert len(ops["chat"]) >= 2 and ops["execute_tool"]
    for s in ops["chat"] + ops["execute_tool"]:
        assert s.parent.span_id == agent.context.span_id
    for s in [agent, *ops["chat"], *ops["execute_tool"]]:   # the conversation and the customer on every span of the run
        assert {k: s.attributes.get(k) for k in BASE} == BASE and s.attributes["gen_ai.agent.name"] == "PortfolioSpecialist"
    for s in ops["chat"]:
        a = s.attributes
        assert s.kind is SpanKind.CLIENT and s.name == f"chat {a['gen_ai.request.model']}" and a["gen_ai.response.model"] == a["gen_ai.request.model"]
        assert a["gen_ai.usage.input_tokens"] > 0 and a["gen_ai.usage.output_tokens"] > 0 and "error.type" not in a
    assert sorted(s.attributes["gen_ai.tool.name"] for s in ops["execute_tool"]) == sorted(res.used)
    for s in ops["execute_tool"]:
        assert s.name == f"execute_tool {s.attributes['gen_ai.tool.name']}" and s.attributes["gen_ai.tool.call.id"] and "error.type" not in s.attributes


def test_a_rejected_model_call_fails_the_model_span_and_the_agent_span(spans, monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_LIMIT_TOKENS", 1)   # every request is too long
    res = valuation_run()
    assert res.outcome == "context_overflow"
    ops = by_operation(spans)
    [agent], [chat] = ops["invoke_agent"], ops["chat"]
    assert chat.attributes["error.type"] == agent.attributes["error.type"] == "ContextWindowExceededError"
    assert chat.status.status_code is StatusCode.ERROR and agent.status.status_code is StatusCode.ERROR
    assert "gen_ai.usage.input_tokens" not in chat.attributes and ops["execute_tool"] == []


def test_a_tool_that_breaks_fails_its_span_and_the_agent_still_answers(spans, monkeypatch):
    async def broken(name, args):
        raise RuntimeError("portfolio-service exploded")
    monkeypatch.setattr(tools, "backend", broken)
    res = valuation_run()
    assert res.outcome == "error" and res.answer
    ops = by_operation(spans)
    [agent], [tool] = ops["invoke_agent"], ops["execute_tool"]
    assert tool.name == "execute_tool list_assets" and tool.attributes["error.type"] == "RuntimeError" and tool.status.status_code is StatusCode.ERROR
    assert agent.attributes["app.agent.outcome"] == "error" and "error.type" not in agent.attributes   # the agent told the customer; the run itself did not fail
