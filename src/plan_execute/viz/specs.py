"""ChartSpec — sistemin merkezi sözleşmesi (pydantic v2 discriminated union).

Agent bu spec'i JSON string olarak üretir; biz TypeAdapter ile doğrularız
(LLM structured-output hedefi DEĞİL — kod tabanı Union structured-output
belirsizliğinden önce yandığı için, bkz. schemas.py). Doğrulama hatası araca,
oradan agent'a döner → self-repair.

Backend'e ÖZGÜ alan YOK (plotly_layout gibi kaçamak kapıları kıyası bozar).
Chart tipi başına ayrı tool YOK — tek render_chart + bu union.

NOT: `from __future__ import annotations` KULLANILMAZ — annotation'ları string'e
çevirir ve modül seviyesindeki discriminated-union TypeAdapter'ın tip çözümünü
kırar (PydanticUserError: not fully defined).
"""

from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Scale = Literal["linear", "log"]


class _BaseSpec(BaseModel):
    """Tüm grafik tiplerinin paylaştığı ortak alanlar."""

    model_config = ConfigDict(extra="forbid")  # backend'e özgü kaçak alanları reddet

    df_id: str = Field(description="render edilecek DataFrame'in kimliği (run_sql/load çıktısı).")
    x: str = Field(description="x ekseni için kolon adı.")
    y: Optional[str] = Field(default=None, description="y ekseni için kolon adı (histogramda opsiyonel).")
    title: Optional[str] = Field(default=None, description="grafik başlığı.")
    color: Optional[str] = Field(default=None, description="renk/gruplama için kolon adı.")
    facet: Optional[str] = Field(default=None, description="küçük-çoklu (facet) için kolon adı.")
    x_scale: Scale = Field(default="linear", description="x ekseni ölçeği.")
    y_scale: Scale = Field(default="linear", description="y ekseni ölçeği.")
    # Eksen/legend başlıkları: kolon adı yerine AÇIKLAYICI etiket ver (ör. "Kapanış ($)").
    x_title: Optional[str] = Field(default=None, description="x ekseni açıklayıcı başlığı (boşsa kolon adı).")
    y_title: Optional[str] = Field(default=None, description="y ekseni açıklayıcı başlığı (boşsa kolon adı).")
    legend_title: Optional[str] = Field(default=None, description="renk gruplaması için legend başlığı (color verildiğinde).")
    # Eksenin 0'dan başlaması: None → akıllı varsayılan (bar/histogram True, diğerleri
    # False; fiyat gibi dar aralıklı serilerde 0'dan başlamak yeri boşa harcar).
    x_zero: Optional[bool] = Field(default=None, description="x ekseni 0'dan başlasın mı? (None=akıllı varsayılan)")
    y_zero: Optional[bool] = Field(default=None, description="y ekseni 0'dan başlasın mı? (None=akıllı varsayılan)")


class LineSpec(_BaseSpec):
    chart_type: Literal["line"] = "line"


class BarSpec(_BaseSpec):
    chart_type: Literal["bar"] = "bar"


class ScatterSpec(_BaseSpec):
    chart_type: Literal["scatter"] = "scatter"


class AreaSpec(_BaseSpec):
    chart_type: Literal["area"] = "area"


class BoxSpec(_BaseSpec):
    chart_type: Literal["box"] = "box"


class HistogramSpec(_BaseSpec):
    chart_type: Literal["histogram"] = "histogram"
    bins: int = Field(default=30, ge=1, le=200, description="histogram kutu (bin) sayısı.")


class HeatmapSpec(_BaseSpec):
    chart_type: Literal["heatmap"] = "heatmap"
    z: str = Field(description="ısı yoğunluğu (renk) için kolon adı.")


ChartSpec = Annotated[
    Union[
        LineSpec, BarSpec, ScatterSpec, AreaSpec,
        BoxSpec, HistogramSpec, HeatmapSpec,
    ],
    Field(discriminator="chart_type"),
]

# Eksenin 0'dan başlaması için akıllı varsayılan: büyüklüğü kodlayan grafiklerde
# (bar/histogram) 0 anlamlıdır; çizgi/nokta/alan gibi trend grafiklerinde 0'dan
# başlamak dar aralıklı seriyi (ör. hisse fiyatı) ezer.
_ZERO_DEFAULT = {"bar": True, "histogram": True}


def axis_zero(spec, axis: str) -> bool:
    """Bir eksenin 0 tabanını içerip içermeyeceği (açık değer > akıllı varsayılan)."""
    explicit = spec.x_zero if axis == "x" else spec.y_zero
    if explicit is not None:
        return explicit
    return _ZERO_DEFAULT.get(spec.chart_type, False)


def axis_title(spec, axis: str) -> Optional[str]:
    """Eksen başlığı: açık başlık > kolon adı."""
    if axis == "x":
        return spec.x_title or spec.x
    return spec.y_title or spec.y

# Agent JSON'unu doğrulamak için tek giriş noktası.
CHART_SPEC_ADAPTER: TypeAdapter = TypeAdapter(ChartSpec)


def parse_spec(raw: str | dict) -> "_BaseSpec":
    """Ham JSON string / dict'i doğrulanmış bir ChartSpec'e çevirir.

    Doğrulama başarısızsa pydantic ValidationError fırlatır; çağıran bunu
    okunur bir hata mesajına çevirip agent'a döndürür.
    """
    if isinstance(raw, (bytes, bytearray, str)):
        return CHART_SPEC_ADAPTER.validate_json(raw)
    return CHART_SPEC_ADAPTER.validate_python(raw)


def referenced_columns(spec: "_BaseSpec") -> List[str]:
    """Spec'in df'te bulunması gereken kolonları (boş olmayanlar)."""
    names = [spec.x, spec.y, spec.color, spec.facet]
    names.append(getattr(spec, "z", None))
    return [n for n in names if n]
