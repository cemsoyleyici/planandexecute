"""SpecValidator — spec'in VERİYE karşı anlamlı olup olmadığını doğrular.

Şema validation'dan (pydantic) AYRI bir katman: pydantic tipleri doğrular, bu
katman spec'in df ile tutarlılığını doğrular. Render'dan ÖNCE çalışır,
deterministiktir, LLM çağrısı yoktur.

- Hatalar (errors) render'ı ENGELLER ve agent'a döner → spec'i düzeltir (self-repair).
- Uyarılar (warnings) render'ı engellemez; RenderResult.warnings'e yazılır.
- Üretilen görsel modele geri gösterilip doğrulatılmaz (LLM'ler görsel muhakemede
  zayıf; maliyeti getirisinden yüksek).
"""

from dataclasses import dataclass, field
from typing import List

import pandas as pd

from .specs import referenced_columns

# Kategorik eksende bunun üstünde benzersiz değer → okunamaz grafik (uyarı).
_MAX_CATEGORIES = 50


@dataclass
class ValidationOutcome:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_temporal(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def _is_measure(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not _is_temporal(series)


def validate_spec(spec, df: pd.DataFrame) -> ValidationOutcome:
    """Spec'i df'e karşı doğrula; hata/uyarı listesi döndür."""
    out = ValidationOutcome()

    # 1) Referans edilen kolon df'te var mı? (diğer kontroller buna bağlı) — HATA
    missing = [c for c in referenced_columns(spec) if c not in df.columns]
    if missing:
        out.errors.append(
            f"Şu kolon(lar) df'te yok: {missing}. Mevcut kolonlar: {list(df.columns)}"
        )
        return out  # kolonlar yoksa kalan kontroller anlamsız

    # 2) df 0 satır — HATA
    if len(df) == 0:
        out.errors.append("df 0 satır içeriyor; boş veriyle grafik üretilmez.")
        return out

    axis_cols = [c for c in (spec.x, spec.y, getattr(spec, "z", None)) if c]

    # 3) Eksende tamamen NaN kolon — HATA
    for c in axis_cols:
        if df[c].isna().all():
            out.errors.append(f"'{c}' kolonu tamamen boş (NaN); eksende kullanılamaz.")
    if out.errors:
        return out

    # 4) Log scale + negatif/sıfır değer — HATA
    for axis, col, scale in (("x", spec.x, spec.x_scale), ("y", spec.y, spec.y_scale)):
        if col and scale == "log" and _is_measure(df[col]):
            if (df[col] <= 0).any():
                out.errors.append(
                    f"{axis} ekseni log ölçekte ama '{col}' negatif/sıfır değer içeriyor."
                )
    if out.errors:
        return out

    # 5) Kategorik eksende 50+ benzersiz değer — UYARI
    for c in axis_cols:
        if not _is_measure(df[c]) and not _is_temporal(df[c]):
            nun = df[c].nunique(dropna=True)
            if nun >= _MAX_CATEGORIES:
                out.warnings.append(
                    f"'{c}' kategorik ekseninde {nun} benzersiz değer var; grafik okunamayabilir."
                )

    # 6) Tek benzersiz değerli seri — UYARI
    for c in axis_cols:
        if df[c].nunique(dropna=True) <= 1:
            out.warnings.append(f"'{c}' tek benzersiz değere sahip; grafik bilgi taşımayabilir.")

    # 7) Temporal alan y'de, ölçüm x'te (ters eksen) — UYARI
    if spec.y and _is_temporal(df[spec.y]) and _is_measure(df[spec.x]):
        out.warnings.append(
            "Zaman alanı y ekseninde, ölçüm x ekseninde görünüyor; eksenler ters olabilir."
        )

    return out
