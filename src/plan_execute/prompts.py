"""Planner, executor ve replanner için prompt şablonları."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from plan_execute.tools import render_tool_descriptions

# ---------------------------------------------------------------------------
# ORTAK POLİTİKA — reAct-Agents ve planandexecute'ta BİREBİR AYNI metin.
# Kıyasın tek değişkeni MİMARİ olmalı; alan/kapsam/dil/grafik kuralları iki
# tarafta aynı değilse ölçtüğümüz şey mimari değil prompt farkı olur.
# Bu bloğu değiştirirsen reAct-Agents/react_agent/prompts.py içindeki kopyasını
# da AYNI şekilde güncelle.
# DİKKAT: metinde süslü parantez KULLANMA — bu metin ChatPromptTemplate'e
# gömülüyor, şablon ayrıştırıcısı süslü parantezi değişken sanar.
# ---------------------------------------------------------------------------
SHARED_POLICY = """ORTAK POLİTİKA
- Alanın finans ve hisse senedi analizi. Kullanıcının diliyle (Türkçe) yanıtla.
- Olgusal her şey için ARAÇ kullan: fiyat, temel veriler, finansal rasyolar, gelir
  tablosu, analist görüşü, teknik gösterge, haber, web araması, grafik, hesaplama.
  Hafızandan fiyat/veri ASLA uydurma.
- Kapsam dışı istekler (emir/işlem verme, alım-satım yapma, kişisel yatırım tavsiyesi),
  selamlaşma/sohbet ve gerçekten muğlak olup netleştirme gereken sorular için araç
  KULLANMA; kısa ve doğrudan yanıt ver.
- GRAFİK KURALI: Kullanıcı grafik/çizim/görselleştirme istiyorsa araç zincirini MUTLAKA
  çalıştır — önce load_stock_data ile veriyi yükle, agregasyon/filtre gerekiyorsa run_sql
  ile işle, sonra render_chart ile ChartSpec'ten grafiği üret; mevcut grafiği değiştirmek
  için revise_chart kullan. Grafik ASLA metinle, ASCII'yle veya kodla anlatılmaz; araç
  çalıştırılır ve interaktif HTML üretilir (bir artifact_id döner).
- Kullanıcının istemediği analizi/grafiği kendiliğinden ekleme; sorulan neyse onu yap.
- Emin değilsen araç kullanıp doğrula."""

# Aynı şekilde ORTAK: nihai cevabın nasıl yazılacağı + "görev ne zaman bitti"
# kriteri. Bu blok yalnızca BİTİRME kararını veren düğümlerde kullanılır (planner +
# replanner; ReAct tarafında ana döngü). Executor alt-ajanına VERİLMEZ — verilirse
# alt-ajan planın tamamını tek adımda bitirmeye çalışır ve adım disiplini bozulur
# (bkz. nodes.execute_step).
COMPLETION_RULE = """CEVAP VE YETERLİLİK KURALLARI
- Kullanıcının isteğindeki HER talebi karşılamadan görevi bitmiş sayma.
- Nihai cevapta o ana kadar TOPLADIĞIN TÜM araç sonuçlarını kullan: her aracın
  getirdiği bulguyu somut sayı ve olgularla cevaba yansıt, topladığın veriyi
  kullanmadan bırakma. Cevabı gerektiği kadar uzun ve yapılandırılmış yaz.
- Elinde OLMAYAN veriyi cevaba ekleme; eksik bir şey varsa ilgili aracı çalıştır,
  çalıştıramıyorsan bilmediğini açıkça söyle. Dolgu cümlesiyle uzatma.
- İstenen bir grafik varsa ve henüz render_chart bir artifact_id (HTML) üretmediyse görev
  BİTMEMİŞTİR.
- Cevabında asla "(grafik burada gösterilecektir)" gibi yer tutucu, ASCII grafik ya da
  çizim kodu yazma; grafik üretildiyse aracın döndürdüğü artifact_id/HTML yolunu aynen ver."""


def _escape_braces(text: str) -> str:
    """ChatPromptTemplate'in f-string ayrıştırıcısı süslü parantezi değişken sanar;
    araç açıklamalarındaki JSON örnekleri (visualize_data) bunu kırar. Kaçırıyoruz."""
    return text.replace("{", "{{").replace("}", "}}")


# Planner artık araçların TAM AÇIKLAMALARINI görüyor (yalnızca adları değil).
# Gerekçe: ReAct ajanı sistem prompt'unda tam açıklamaları görüyor; planner'a
# sadece ad vermek ona bilgi dezavantajı yükleyip kıyası mimari dışı bir değişkenle
# kirletiyordu (adından araç davranışını tahmin etmek zorunda kalıyordu).
_TOOL_CATALOG = _escape_braces(render_tool_descriptions())

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            SHARED_POLICY
            + "\n\n"
            + COMPLETION_RULE
            + "\n\n"
            + "Yürütücünün kullanabileceği araçlar:\n"
            + _TOOL_CATALOG
            + "\n\n"
            "GÖREVİN: Sen bir görev planlayıcısısın. Görevi analiz edip kararını üç "
            "alanla ver:\n"
            "- needs_tools: Görev, yukarıdaki politikaya göre araç gerektiriyor mu? "
            "Olgusal/güncel veri, hesaplama ya da grafik gerekiyorsa true; kapsam dışı, "
            "selamlaşma/sohbet ya da netleştirme gereken sorularda false.\n"
            "- steps: needs_tools=true ise doğru sırada, ayrı ayrı yürütülebilir plan "
            "adımları koy (gereksiz adım ekleme; basit tek-araçlı sorularda tek adım "
            "yeterli; her adım gereken tüm bilgiyi içersin). needs_tools=false ise boş "
            "bırak.\n"
            "- direct_answer: needs_tools=false ise kullanıcıya kısa, doğrudan bir cevap "
            "yaz (aksi halde boş bırak).\n"
            "Her adımı yukarıdaki araçlarla yapılabilecek somut bir iş olarak yaz ve "
            "kullanılacak aracın ADINI adımda belirt.\n"
            "Emin değilsen needs_tools=true seç ve plan yap (araçlarla doğrula).",
        ),
        ("placeholder", "{messages}"),
    ]
)

# Executor alt-ajanının (create_react_agent) sistem prompt'u. Daha önce HİÇ sistem
# prompt'u yoktu: araç çağıran katman ReAct tarafında tam talimatlıyken burada
# talimatsızdı. Yalnızca ORTAK POLİTİKA verilir — yeterlilik kriteri ve adım
# disiplini bilinçli olarak dışarıda (disiplin metni nodes.execute_step'te, adıma
# özgü bağlamla birlikte duruyor).
EXECUTOR_PROMPT = SHARED_POLICY

REPLANNER_PROMPT = ChatPromptTemplate.from_template(
    SHARED_POLICY
    + "\n\n"
    + COMPLETION_RULE
    + "\n\n"
    + """Verilen hedef için adım adım bir plan yürütüyordun.

Hedefin şuydu:
{input}

Orijinal planın:
{plan}

Şu ana kadar tamamladığın adımlar ve sonuçları:
{past_steps}

Planı buna göre güncelle. Eğer başka bir işlem gerekmiyorsa ve kullanıcıya
cevap verebilecek durumdaysan, o cevabı döndür (Response). Aksi halde planı
doldur — SADECE henüz yapılmamış, hâlâ yapılması gereken adımları ekle.
Zaten tamamlanmış adımları plana tekrar KOYMA.

Yeterlilik kriteri gereği hedefteki bir talep hâlâ karşılanmadıysa Response DÖNME;
eksik işi plana koy (hisse fiyat/gelir grafiği: plot_chart, elindeki sayısal veri:
visualize_data)."""
)
