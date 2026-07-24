"""ArtifactStore + render pipeline (validate → render → sakla).

Her render bir ArtifactRef üretir; recipe zorunludur (revise_chart bunun üstüne
kuruludur — SQL'i yeniden çalıştırmaz, spec'i mutate edip yeniden render eder).
assumptions: doğal dil sorgusundaki belirsizlik kararlarının kaydı (çoklu aday
grafik ÜRETİLMEZ — regenerate modeliyle uyumsuz).

Bu modül repo-özel yol bilmez (viz/ byte-identical): HTML'in yazılacağı dizin
(out_dir) çağıran tarafından (tools.py, CHARTS_DIR) verilir.
"""

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from .factory import get_renderer
from .renderers import RenderOptions, _dropped_na_count
from .validate import validate_spec


class SpecError(Exception):
    """Semantik doğrulama hatası — mesaj agent'a döner (self-repair)."""


@dataclass
class ArtifactRef:
    artifact_id: str
    backend: str
    html_path: str
    alt_text: str
    recipe: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)


def _alt_text(spec) -> str:
    base = f"{spec.chart_type} grafiği"
    if spec.title:
        base += f": {spec.title}"
    axes = f" (x={spec.x}" + (f", y={spec.y}" if spec.y else "") + ")"
    return base + axes


def _assumptions(spec, df: pd.DataFrame) -> List[str]:
    """Render sırasında yapılan deterministik varsayımların kaydı."""
    notes = [f"grafik tipi '{spec.chart_type}' seçildi (x={spec.x}"
             + (f", y={spec.y}" if spec.y else "") + ")"]
    dropped = _dropped_na_count(df, spec)
    if dropped:
        notes.append(f"eksende null içeren {dropped} satır çizimde hariç tutuldu")
    if spec.color:
        notes.append(f"seriler '{spec.color}' kolonuna göre renklendirildi")
    if spec.facet:
        notes.append(f"'{spec.facet}' kolonuna göre küçük-çoklu (facet) uygulandı")
    for axis, scale in (("x", spec.x_scale), ("y", spec.y_scale)):
        if scale == "log":
            notes.append(f"{axis} ekseni log ölçeğe ayarlandı")
    # 0 tabanı kararı yalnızca akıllı varsayılan devredeyken ve trend grafiğinde not edilir.
    if spec.y and spec.y_zero is None and spec.chart_type in ("line", "scatter", "area"):
        notes.append("y ekseni veri aralığına göre ölçeklendi (0'dan başlamıyor)")
    return notes


class ArtifactStore:
    """artifact_id -> ArtifactRef deposu (modül singleton)."""

    def __init__(self) -> None:
        self._refs: Dict[str, ArtifactRef] = {}

    def get(self, artifact_id: str) -> ArtifactRef:
        if artifact_id not in self._refs:
            raise KeyError(f"artifact_id '{artifact_id}' bulunamadı.")
        return self._refs[artifact_id]

    def _add(self, ref: ArtifactRef) -> None:
        self._refs[ref.artifact_id] = ref

    def clear(self) -> None:
        self._refs.clear()


STORE = ArtifactStore()


def build_artifact(
    spec,
    df: pd.DataFrame,
    df_id: str,
    out_dir: str,
    *,
    sql_query: Optional[str] = None,
    opts: Optional[RenderOptions] = None,
) -> ArtifactRef:
    """Semantik doğrula → render (HTML) → diske yaz → sakla → ArtifactRef.

    Semantik hata varsa SpecError fırlatır (render edilmez); çağıran mesajı
    agent'a döndürür. Uyarılar ref.warnings'e yazılır, render'ı engellemez.
    """
    outcome = validate_spec(spec, df)
    if not outcome.ok:
        raise SpecError("; ".join(outcome.errors))

    renderer = get_renderer()
    result = renderer.render(spec, df, opts or RenderOptions())
    result.warnings.extend(outcome.warnings)

    artifact_id = uuid.uuid4().hex[:12]
    os.makedirs(out_dir, exist_ok=True)
    html_path = os.path.join(out_dir, f"{result.backend}_{spec.chart_type}_{artifact_id}.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(result.html)

    assumptions = _assumptions(spec, df)
    recipe = {
        "sql_query": sql_query,
        "chart_spec": spec.model_dump(),
        "source_refs": [df_id],
        "backend": result.backend,
        "render_ms": round(result.render_ms, 1),
        "assumptions": assumptions,
    }
    ref = ArtifactRef(
        artifact_id=artifact_id, backend=result.backend, html_path=html_path,
        alt_text=_alt_text(spec), recipe=recipe, warnings=result.warnings,
    )
    STORE._add(ref)
    return ref


def revise_artifact(artifact_id: str, mutation: Dict[str, Any], out_dir: str,
                    df_getter) -> ArtifactRef:
    """Mevcut artifact'ın spec'ini mutasyonla güncelle, SQL çalıştırmadan yeniden
    render et. df_getter(df_id) çağrılarak orijinal DataFrame yeniden alınır.
    """
    from .specs import parse_spec

    ref = STORE.get(artifact_id)
    spec_dict = dict(ref.recipe["chart_spec"])
    if not isinstance(mutation, dict) or not mutation:
        raise SpecError("mutation boş; değiştirilecek alan(lar)ı JSON nesnesi olarak ver.")
    spec_dict.update(mutation)
    spec = parse_spec(spec_dict)  # şema hatası ValidationError → çağıran yakalar

    df_id = ref.recipe["source_refs"][0]
    df = df_getter(df_id)
    return build_artifact(spec, df, df_id, out_dir, sql_query=ref.recipe.get("sql_query"))
