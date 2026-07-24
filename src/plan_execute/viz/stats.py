"""İstatistiksel çıkarım (inferential) katmanı — scipy.stats.

DuckDB betimsel/aggregate istatistiği zaten yapar (corr, stddev, skewness, kurtosis,
quantile, regr_*); bu modül SQL'in yapamadığını ekler: p-değeri, hipotez ve normallik
testleri, korelasyon anlamlılığı, p-değerli doğrusal regresyon. Registry'deki bir df
üzerinde çalışır; scipy fonksiyon içinde (lazy) import edilir ki paket kurulu değilse
tools.py yine import edilebilsin.
"""

import numpy as np
import pandas as pd


def _num_col(df: pd.DataFrame, name):
    """Kolonu sayısal seriye çevir; yoksa okunur hata ver."""
    if not name or name not in df.columns:
        raise ValueError(f"'{name}' kolonu df'te yok. Mevcut kolonlar: {list(df.columns)}")
    return pd.to_numeric(df[name], errors="coerce")


def _pair(df, spec):
    """x ve y'yi al, ortak NaN'leri düşür, eşleşmiş seriler döndür."""
    x = _num_col(df, spec.get("x"))
    y = _num_col(df, spec.get("y"))
    mask = ~(x.isna() | y.isna())
    return x[mask], y[mask]


def _sig(p, alpha=0.05):
    return f"p={p:.4g} ({'anlamlı' if p < alpha else 'anlamlı DEĞİL'}, α={alpha})"


def _corr_strength(r):
    a = abs(r)
    s = ("ihmal edilebilir" if a < 0.1 else "zayıf" if a < 0.3 else
         "orta" if a < 0.5 else "belirgin" if a < 0.7 else "güçlü")
    return f"{'pozitif' if r >= 0 else 'negatif'} {s} ilişki"


def _pearson(df, spec, stats):
    x, y = _pair(df, spec)
    if len(x) < 3:
        raise ValueError("Yeterli eşleşmiş gözlem yok (n<3).")
    r, p = stats.pearsonr(x, y)
    return (f"Pearson korelasyonu ({spec['x']} ~ {spec['y']}): r={r:.4f}, {_sig(p)}, "
            f"n={len(x)}. Yorum: {_corr_strength(r)}.")


def _spearman(df, spec, stats):
    x, y = _pair(df, spec)
    if len(x) < 3:
        raise ValueError("Yeterli eşleşmiş gözlem yok (n<3).")
    rho, p = stats.spearmanr(x, y)
    return (f"Spearman sıra korelasyonu ({spec['x']} ~ {spec['y']}): rho={rho:.4f}, "
            f"{_sig(p)}, n={len(x)}. Yorum: {_corr_strength(rho)}.")


def _linregress(df, spec, stats):
    x, y = _pair(df, spec)
    if len(x) < 3:
        raise ValueError("Regresyon için yeterli gözlem yok (n<3).")
    res = stats.linregress(x, y)
    return (f"Doğrusal regresyon ({spec['y']} ~ {spec['x']}): eğim={res.slope:.4g} "
            f"(SH={res.stderr:.3g}), kesişim={res.intercept:.4g}, r={res.rvalue:.4f}, "
            f"R²={res.rvalue ** 2:.4f}, eğim {_sig(res.pvalue)}, n={len(x)}.")


def _ttest_ind(df, spec, stats):
    x = _num_col(df, spec.get("x")).dropna()
    y = _num_col(df, spec.get("y")).dropna()
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Her grup için n≥2 gerekir.")
    t, p = stats.ttest_ind(x, y, equal_var=False)  # Welch (eşit varyans varsayma)
    fark = "farklı" if p < 0.05 else "farklı DEĞİL"
    return (f"Bağımsız iki örneklem t-testi (Welch) {spec['x']} vs {spec['y']}: "
            f"t={t:.4f}, {_sig(p)}. Ortalamalar: {x.mean():.4g} / {y.mean():.4g}, "
            f"n={len(x)}/{len(y)}. → Ortalamalar istatistiksel olarak {fark}.")


def _ttest_1samp(df, spec, stats):
    x = _num_col(df, spec.get("x")).dropna()
    mu = float(spec.get("popmean", 0))
    if len(x) < 2:
        raise ValueError("n≥2 gerekir.")
    t, p = stats.ttest_1samp(x, mu)
    fark = "anlamlı şekilde farklı" if p < 0.05 else "anlamlı şekilde farklı DEĞİL"
    return (f"Tek örneklem t-testi ({spec['x']} vs μ0={mu}): t={t:.4f}, {_sig(p)}, "
            f"örneklem ortalaması={x.mean():.4g}, n={len(x)}. → Ortalama μ0'dan {fark}.")


def _normality(df, spec, stats):
    x = _num_col(df, spec.get("x")).dropna()
    n = len(x)
    if n < 3:
        raise ValueError("Normallik testi için n<3 yetersiz.")
    if n <= 5000:
        stat, p = stats.shapiro(x)
        name = "Shapiro-Wilk"
    else:
        stat, p = stats.normaltest(x)
        name = "D'Agostino-Pearson"
    verdict = "normal dağılımdan SAPIYOR" if p < 0.05 else "normal dağılıma uygun"
    return (f"Normallik testi ({name}, {spec['x']}, n={n}): stat={stat:.4f}, "
            f"{_sig(p)} → dağılım {verdict}.")


def _describe(df, spec, stats):
    x = _num_col(df, spec.get("x")).dropna()
    if len(x) < 1:
        raise ValueError("Veri yok.")
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return (f"Betimsel özet ({spec['x']}, n={len(x)}): mean={x.mean():.4g}, "
            f"std={x.std(ddof=1):.4g}, çarpıklık(skew)={stats.skew(x):.4g}, "
            f"basıklık(kurtosis)={stats.kurtosis(x):.4g}, min={x.min():.4g}, Q1={q1:.4g}, "
            f"medyan={med:.4g}, Q3={q3:.4g}, max={x.max():.4g}.")


_TESTS = {
    "pearson": _pearson,
    "spearman": _spearman,
    "linregress": _linregress,
    "ttest_ind": _ttest_ind,
    "ttest_1samp": _ttest_1samp,
    "normality": _normality,
    "describe": _describe,
}


def run_stats(df: pd.DataFrame, spec: dict) -> str:
    """spec['test'] testini df üzerinde çalıştırıp okunur bir sonuç metni döndürür.

    Geçersiz test / kolon durumunda ValueError fırlatır; çağıran (tool) bunu agent'a
    döndürür (self-repair). scipy lazy import edilir.
    """
    from scipy import stats

    test = str(spec.get("test") or "").lower().strip()
    if test not in _TESTS:
        raise ValueError(f"Bilinmeyen test '{test}'. Seçenekler: {sorted(_TESTS)}.")
    return _TESTS[test](df, spec, stats)
