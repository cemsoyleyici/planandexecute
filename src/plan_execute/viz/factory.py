"""Backend seçimi — tek config anahtarı: RENDER_BACKEND=plotly|altair.

Startup'ta bir kez çözülür (lru_cache). Agent hangi backend'in aktif olduğunu
BİLMEZ; tool şeması backend'e göre değişmez. Bilinmeyen değer → açık hata.

viz/ paketi iki repoda BYTE-IDENTICAL tutulur; bu yüzden burada repo-özel bir
config modülü (plan_execute.config) import edilmez, doğrudan os.getenv okunur.
Plan-Execute tarafında aynı env değeri config.Settings.render_backend'e de
yansıtılır (tek kaynak: RENDER_BACKEND ortam değişkeni).
"""

import os
from functools import lru_cache

from .renderers import AltairRenderer, ChartRenderer, PlotlyRenderer

_BACKENDS = {"altair": AltairRenderer, "plotly": PlotlyRenderer}


def get_backend_name() -> str:
    return (os.getenv("RENDER_BACKEND") or "altair").strip().lower()


@lru_cache(maxsize=None)
def _build(name: str) -> ChartRenderer:
    if name not in _BACKENDS:
        raise RuntimeError(
            f"Geçersiz RENDER_BACKEND='{name}'. Seçenekler: {sorted(_BACKENDS)}."
        )
    return _BACKENDS[name]()


def get_renderer() -> ChartRenderer:
    """Aktif backend'in renderer örneğini döndürür (startup'ta çözülür, cache'li)."""
    return _build(get_backend_name())
