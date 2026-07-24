"""Görselleştirme katmanı: DuckDB analiz + config ile değiştirilebilir HTML render.

Bu alt-paket iki repoda (plan_execute / react_agent) BYTE-IDENTICAL tutulur —
repo-özel hiçbir modül import etmez, config'i os.getenv üzerinden okur.
"""

from .artifacts import (
    STORE,
    ArtifactRef,
    SpecError,
    build_artifact,
    revise_artifact,
)
from .factory import get_backend_name, get_renderer
from .registry import REGISTRY, columns_schema, preview_records
from .renderers import RenderOptions, RenderResult
from .specs import CHART_SPEC_ADAPTER, ChartSpec, parse_spec
from .stats import run_stats
from .validate import validate_spec

__all__ = [
    "REGISTRY", "columns_schema", "preview_records",
    "ChartSpec", "CHART_SPEC_ADAPTER", "parse_spec",
    "validate_spec",
    "RenderOptions", "RenderResult",
    "get_renderer", "get_backend_name",
    "STORE", "ArtifactRef", "SpecError", "build_artifact", "revise_artifact",
    "run_stats",
]
