"""Render katmanı — ChartSpec → interaktif HTML.

İki backend de HTML üretir (Plotly `fig.to_html`, Altair `chart.to_html`); PNG/
Kaleido/Chrome yok. Tool şeması backend'e göre DEĞİŞMEZ — ikisi de aynı ChartSpec'i
alır. Backend'ler arası görsel fark (palet, legend, eksen yerleşimi) beklenen
durumdur; kıyasın amacı budur. Font ve boyut sabittir ki fark ölçülebilsin.

NOT (çevrimiçi): İki backend de JS'yi CDN'den yükler (Plotly include_plotlyjs="cdn",
Altair vegaembed varsayılanı). HTML'i açan makinede internet gerekir; bu simetriktir,
kıyası bozmaz.
"""

import time
from dataclasses import dataclass, field
from typing import List, Protocol

import pandas as pd

from .specs import axis_title, axis_zero, referenced_columns


@dataclass(frozen=True)
class RenderOptions:
    """Sabit render parametreleri (agent'a AÇILMAZ; kıyas için sabitlenir).

    Boyut, sohbet balonuna sığacak şekilde ölçülüdür (taşmayı önler). İki backend de
    aynı sabit boyutu kullanır → kıyas geçerliliği korunur.
    """

    width_px: int = 720
    height_px: int = 430
    font_family: str = "DejaVu Sans, Arial, sans-serif"


@dataclass
class RenderResult:
    html: str
    backend: str
    render_ms: float
    warnings: List[str] = field(default_factory=list)


class ChartRenderer(Protocol):
    name: str

    def render(self, spec, df: pd.DataFrame, opts: RenderOptions) -> RenderResult:
        ...


def _dropped_na_count(df: pd.DataFrame, spec) -> int:
    """Eksende NaN içeren, çizimde düşecek satır sayısı (assumptions için)."""
    cols = [c for c in referenced_columns(spec) if c in df.columns]
    if not cols:
        return 0
    return int(df[cols].isna().any(axis=1).sum())


# --- Altair ------------------------------------------------------------------

class AltairRenderer:
    name = "altair"

    def render(self, spec, df: pd.DataFrame, opts: RenderOptions) -> RenderResult:
        import altair as alt

        t0 = time.perf_counter()
        enc = self._encoding(alt, spec)
        chart = self._mark(alt, spec, df).encode(**enc)
        chart = chart.properties(
            width=opts.width_px, height=opts.height_px,
            title=spec.title or "",
        ).configure_axis(
            labelFont=opts.font_family, titleFont=opts.font_family,
        ).configure_title(font=opts.font_family)
        html = chart.to_html()
        return RenderResult(html=html, backend=self.name,
                            render_ms=(time.perf_counter() - t0) * 1000)

    @staticmethod
    def _mark(alt, spec, df):
        base = alt.Chart(df)
        marks = {
            "line": base.mark_line, "bar": base.mark_bar,
            "scatter": base.mark_circle, "area": base.mark_area,
            "box": base.mark_boxplot, "histogram": base.mark_bar,
            "heatmap": base.mark_rect,
        }
        return marks[spec.chart_type]()

    @staticmethod
    def _scale(alt, spec, axis):
        """Eksen ölçeği: log tipi + 0 tabanı (akıllı varsayılan/açık değer)."""
        scale = spec.x_scale if axis == "x" else spec.y_scale
        kw = {"zero": axis_zero(spec, axis)}
        if scale == "log":
            kw["type"] = "log"
        return alt.Scale(**kw)

    def _encoding(self, alt, spec):
        enc = {}
        if spec.chart_type == "histogram":
            enc["x"] = alt.X(spec.x, bin=alt.Bin(maxbins=spec.bins),
                             title=axis_title(spec, "x"))
            enc["y"] = alt.Y("count()", title=spec.y_title or "sayı")
        else:
            enc["x"] = alt.X(spec.x, scale=self._scale(alt, spec, "x"),
                             title=axis_title(spec, "x"))
            if spec.y:
                enc["y"] = alt.Y(spec.y, scale=self._scale(alt, spec, "y"),
                                 title=axis_title(spec, "y"))
        legend = alt.Legend(title=spec.legend_title) if spec.legend_title else alt.Undefined
        if spec.chart_type == "heatmap":
            enc["color"] = alt.Color(getattr(spec, "z"), legend=legend)
        elif spec.color:
            enc["color"] = alt.Color(spec.color, legend=legend)
        if spec.facet:
            enc["facet"] = alt.Facet(spec.facet, columns=3)
        return enc


# --- Plotly ------------------------------------------------------------------

class PlotlyRenderer:
    name = "plotly"

    def render(self, spec, df: pd.DataFrame, opts: RenderOptions) -> RenderResult:
        import plotly.express as px

        t0 = time.perf_counter()
        fig = self._figure(px, spec, df)
        fig.update_layout(
            width=opts.width_px, height=opts.height_px,
            font_family=opts.font_family,
            title=spec.title or None,
        )
        # Eksen başlıkları (açıklayıcı) + 0 tabanı (akıllı varsayılan/açık değer).
        fig.update_xaxes(title_text=axis_title(spec, "x"),
                         type="log" if spec.x_scale == "log" else None,
                         rangemode="tozero" if axis_zero(spec, "x") else "normal")
        if spec.y or spec.chart_type == "histogram":
            fig.update_yaxes(title_text=axis_title(spec, "y") or "sayı",
                             type="log" if spec.y_scale == "log" else None,
                             rangemode="tozero" if axis_zero(spec, "y") else "normal")
        if spec.legend_title:
            fig.update_layout(legend_title_text=spec.legend_title)
        # Kaleido/Chrome gerekmez: HTML çıktısı, JS CDN'den.
        html = fig.to_html(full_html=True, include_plotlyjs="cdn")
        return RenderResult(html=html, backend=self.name,
                            render_ms=(time.perf_counter() - t0) * 1000)

    @staticmethod
    def _figure(px, spec, df):
        common = {}
        if spec.color:
            common["color"] = spec.color
        if spec.facet:
            common["facet_col"] = spec.facet
        ct = spec.chart_type
        if ct == "line":
            return px.line(df, x=spec.x, y=spec.y, **common)
        if ct == "bar":
            return px.bar(df, x=spec.x, y=spec.y, **common)
        if ct == "scatter":
            return px.scatter(df, x=spec.x, y=spec.y, **common)
        if ct == "area":
            return px.area(df, x=spec.x, y=spec.y, **common)
        if ct == "box":
            return px.box(df, x=spec.x, y=spec.y, **common)
        if ct == "histogram":
            return px.histogram(df, x=spec.x, nbins=spec.bins, **common)
        if ct == "heatmap":
            return px.density_heatmap(df, x=spec.x, y=spec.y, z=getattr(spec, "z"),
                                      histfunc="avg")
        raise ValueError(f"Bilinmeyen chart_type: {ct}")
