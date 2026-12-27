"""OpenTelemetry setup and low-cardinality model/ingestion instrumentation."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

LOGGER = logging.getLogger(__name__)
_CONFIGURED = False
_LOCK = threading.Lock()


def configure_telemetry() -> None:
    """Configure process-wide tracing/metrics once; OTLP export is opt-in."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    with _LOCK:
        if _CONFIGURED:
            return
        resource = Resource.create({
            "service.name": os.getenv("OTEL_SERVICE_NAME", "stateful-agent"),
            "service.version": "0.6.0",
        })
        tracer_provider = TracerProvider(resource=resource)
        readers = []
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            readers.append(PeriodicExportingMetricReader(OTLPMetricExporter()))
        trace.set_tracer_provider(tracer_provider)
        metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=readers))
        _CONFIGURED = True


def get_tracer():
    return trace.get_tracer("stateful_agent")


def _instruments():
    meter = metrics.get_meter("stateful_agent")
    return (
        meter.create_counter("gen_ai.client.token.usage", unit="{token}"),
        meter.create_counter("gen_ai.client.estimated_cost", unit="USD"),
        meter.create_histogram("gen_ai.client.duration", unit="s"),
        meter.create_counter("ingestion.files", unit="{file}"),
        meter.create_counter("ingestion.bytes", unit="By"),
        meter.create_counter("ingestion.chunks", unit="{chunk}"),
        meter.create_counter("ingestion.ocr_pages", unit="{page}"),
        meter.create_histogram("ingestion.duration", unit="ms"),
    )


def _model_prices() -> dict[str, dict[str, float]]:
    try:
        parsed = json.loads(os.getenv("MODEL_PRICING_USD_PER_1M", "{}").strip() or "{}")
    except json.JSONDecodeError:
        LOGGER.warning("MODEL_PRICING_USD_PER_1M is invalid JSON; cost estimates disabled")
        return {}
    if not isinstance(parsed, dict):
        return {}
    prices = {}
    for model, rates in parsed.items():
        if not isinstance(model, str) or not isinstance(rates, dict):
            continue
        try:
            input_rate, output_rate = float(rates["input"]), float(rates["output"])
        except (KeyError, TypeError, ValueError):
            continue
        rates_are_valid = (
            math.isfinite(input_rate)
            and math.isfinite(output_rate)
            and input_rate >= 0
            and output_rate >= 0
        )
        if rates_are_valid:
            prices[model] = {"input": input_rate, "output": output_rate}
    return prices


def record_llm_usage(
    span: Any,
    model: str,
    usage: Any,
    duration_seconds: float,
) -> dict[str, int | float | None]:
    """Record token use and optional estimated USD cost, never prompt/answer content."""
    tokens, costs, latency, *_ = _instruments()
    input_tokens = int(
        getattr(usage, "prompt_tokens", None)
        or getattr(usage, "input_tokens", None)
        or 0
    )
    output_tokens = int(
        getattr(usage, "completion_tokens", None)
        or getattr(usage, "output_tokens", None)
        or 0
    )
    total_tokens = int(getattr(usage, "total_tokens", None) or input_tokens + output_tokens)
    attributes = {"gen_ai.request.model": model}
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
    span.set_attribute("gen_ai.usage.total_tokens", total_tokens)
    tokens.add(input_tokens, {**attributes, "token.type": "input"})
    tokens.add(output_tokens, {**attributes, "token.type": "output"})
    latency.record(max(0.0, duration_seconds), attributes)
    rates = _model_prices().get(model)
    estimated_cost = None
    if rates is not None:
        estimated_cost = (
            input_tokens * rates["input"] + output_tokens * rates["output"]
        ) / 1_000_000
        span.set_attribute("gen_ai.cost.estimated_usd", estimated_cost)
        costs.add(estimated_cost, attributes)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost,
    }


def record_ingestion_metrics(
    *,
    status: str,
    extension: str,
    bytes_processed: int,
    chunks: int,
    ocr_pages: int,
    duration_ms: float,
) -> None:
    _, _, _, files, byte_counter, chunk_counter, ocr_counter, duration = _instruments()
    attributes = {"ingestion.status": status, "file.extension": extension}
    files.add(1, attributes)
    byte_counter.add(max(0, bytes_processed), attributes)
    chunk_counter.add(max(0, chunks), attributes)
    ocr_counter.add(max(0, ocr_pages), attributes)
    duration.record(max(0.0, duration_ms), attributes)
