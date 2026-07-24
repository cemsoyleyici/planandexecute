"""In-process DataFrame deposu + read-only DuckDB sorgu katmanı.

Veri ASLA LLM context'ine girmez: araçlar yalnızca df_id + şema + küçük bir
preview döndürür. Registry ve DuckDB bağlantısı modül seviyesi tekil (singleton)
nesnelerdir — TOOLS/CHARTS_DIR gibi, aynı process içinde bütün araç çağrıları
arasında paylaşılır (df_id bir adımdan diğerine metin olarak taşınır).
"""

from __future__ import annotations

import threading
from typing import Any

import duckdb
import pandas as pd

# run_sql yalnızca okuma amaçlıdır: ilk anlamlı kelime SELECT/WITH değilse ya da
# birden fazla ifade varsa reddedilir. enable_external_access=false ile birlikte
# (bkz. _new_connection) agent keyfi dosya/path okuyamaz, DDL/DML çalıştıramaz.
_ALLOWED_PREFIXES = ("select", "with")


def _sanitize_table_name(name: str) -> str:
    """Tablo adını güvenli bir tanımlayıcıya indir (SQL enjeksiyonu/gürültü)."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in name.strip().lower())
    safe = safe.strip("_") or "t"
    if safe[0].isdigit():
        safe = f"t_{safe}"
    return safe


def _new_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    # Harici erişim kapalı: parquet/csv/http gibi dosya kaynaklarını okuyamaz.
    con.execute("SET enable_external_access=false")
    return con


class DataFrameRegistry:
    """Tek-kimlikli DataFrame deposu: her DataFrame'in HANDLE'ı hem df_id (render_chart)
    hem de DuckDB tablo adıdır (run_sql'de FROM <handle>). Böylece df_id/tablo-adı ikiliği
    ve ondan doğan 'FROM df_id' karışıklığı ortadan kalkar.

    İsimlendirme DETERMİNİSTİK: aynı ad tekrar yüklenirse ÜZERİNE YAZILIR (_2 soneki YOK).
    Böylece 'AAPL 1y 1d' her zaman 'aapl_1y_1d' tablosudur — agent adı güvenle tahmin eder.
    """

    def __init__(self) -> None:
        self._frames: dict[str, pd.DataFrame] = {}
        self._con = _new_connection()
        self._counter = 0  # adsız sonuçlar için (run_sql): q1, q2, ...
        self._lock = threading.Lock()

    def put(self, df: pd.DataFrame, name: str | None = None) -> str:
        """DataFrame'i sakla ve DuckDB view olarak register et; HANDLE döndür.

        name verilirse deterministik handle = sanitize(name) (varsa üzerine yazılır).
        Verilmezse (run_sql sonucu) benzersiz artan handle: q1, q2, ...
        Dönen handle hem df_id hem tablo adıdır.
        """
        with self._lock:
            if name:
                handle = _sanitize_table_name(name)
            else:
                self._counter += 1
                handle = f"q{self._counter}"
            self._frames[handle] = df
            self._con.register(handle, df)  # aynı ad varsa temiz overwrite
        return handle

    def get(self, handle: str) -> pd.DataFrame:
        if handle not in self._frames:
            raise KeyError(f"df_id '{handle}' bulunamadı (yüklü tablolar: {self.table_names()})")
        return self._frames[handle]

    def has(self, handle: str) -> bool:
        return handle in self._frames

    def table_names(self) -> list[str]:
        return sorted(self._frames.keys())

    def run_sql(self, query: str, timeout_s: float = 30.0) -> pd.DataFrame:
        """Read-only SQL çalıştır, sonucu DataFrame döndür.

        SELECT/WITH dışındaki ifadeler ve çoklu ifade reddedilir. timeout_s
        süresinde bitmezse sorgu interrupt edilir (best-effort).
        """
        stmt = query.strip().rstrip(";").strip()
        if not stmt:
            raise ValueError("Boş sorgu.")
        if ";" in stmt:
            raise ValueError("Tek bir SELECT ifadesi gönder (çoklu ifade yasak).")
        if not stmt.lower().startswith(_ALLOWED_PREFIXES):
            raise ValueError("Yalnızca SELECT/WITH sorgularına izin var (DDL/DML yasak).")

        timer = threading.Timer(timeout_s, self._con.interrupt)
        timer.start()
        try:
            with self._lock:
                return self._con.execute(stmt).fetch_df()
        finally:
            timer.cancel()

    def clear(self) -> None:
        """Depoyu ve DuckDB view'larını temizle (turlar arası bayat tablo birikmesin)."""
        with self._lock:
            self._frames.clear()
            self._counter = 0
            self._con.close()
            self._con = _new_connection()


def columns_schema(df: pd.DataFrame) -> list[dict[str, str]]:
    """Kolon adı + dtype listesi (LLM'e verilecek şema — veri değil)."""
    return [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns]


def preview_records(df: pd.DataFrame, n: int = 5) -> list[dict[str, Any]]:
    """İlk n satırı JSON-serileştirilebilir kayıt listesine çevir (preview)."""
    head = df.head(n).copy()
    for col in head.columns:
        if pd.api.types.is_datetime64_any_dtype(head[col]):
            head[col] = head[col].astype(str)
    return head.to_dict(orient="records")


# Modül seviyesi tekil: tüm araç çağrıları bunu paylaşır.
REGISTRY = DataFrameRegistry()
