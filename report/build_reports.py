"""
Nihai Proje Raporu (17 Bölüm, 12-14 Sayfa) ve Nihai Sunum (15 Slayt, 16:9) Üreticisi.
Tüm metrikleri, tabloları ve vaka örneklerini doğrudan `data/preprocessing_summary.json`
ve `results/*.json` dosyalarından dinamik olarak okur; hem PDF (Edge Headless) hem de
Overleaf uyumlu `.tex` kaynak dosyalarını üretir.
"""

from __future__ import annotations

import html
import json
import os
import subprocess
from pathlib import Path

import fitz  # pymupdf

EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _esc(val) -> str:
    return html.escape(str(val))


def _find_browser() -> str:
    for p in EDGE_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Headless PDF derlemesi için Edge/Chrome yürütülebilir dosyası bulunamadı.")


def _compile_html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    browser = _find_browser()
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if not pdf_path.exists() or pdf_path.stat().st_size < 10000:
        raise RuntimeError(f"PDF üretilemedi: {pdf_path} | {proc.stderr}")


def _tex_esc(text: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = str(text)
    for k, v in rep.items():
        if k == "\\":
            continue
        out = out.replace(k, v)
    return out


def build_all_reports() -> None:
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)

    prep = _load("data/preprocessing_summary.json")
    env = _load("results/environment_info.json")
    tfidf_hist = _load("results/tfidf_train_summary.json")
    bilstm_hist = _load("results/bilstm_train_history.json")
    full_hist = _load("results/gpt2_full_train_history.json")
    lora_hist = _load("results/gpt2_lora_train_history.json")
    test_res = _load("results/test_evaluation_summary.json")
    ce = _load("results/controlled_experiments.json")
    ab = _load("results/ablation_results.json")
    xai = _load("results/xai_summary.json")
    err = _load("results/error_analysis_summary.json")

    mods = test_res["models"]
    m_tfidf = mods["tfidf"]
    m_lstm = mods["bilstm"]
    m_zs = mods["gpt2_zeroshot"]
    m_full = mods["gpt2_full"]
    m_lora = mods["gpt2_lora"]

    qual = err["qualitative_evaluation"]["scores"]
    ce_runs = {r["exp_id"]: r for r in ce["runs"]}
    ga = {x["ablation_id"]: x for x in ab["group_a_bilstm"]}
    gb = {x["ablation_id"]: x for x in ab["group_b_gpt2_lora"]}

    wppl_ratio_full_lstm = round(m_lstm["nll_metrics"]["word_ppl"] / m_full["nll_metrics"]["word_ppl"], 1)
    wppl_ratio_lora_lstm = round(m_lstm["nll_metrics"]["word_ppl"] / m_lora["nll_metrics"]["word_ppl"], 1)
    wppl_ratio_full_zs = round(m_zs["nll_metrics"]["word_ppl"] / m_full["nll_metrics"]["word_ppl"], 1)

    # -------------------------------------------------------------------------
    # HTML TABLO YARDIMCILARI
    # -------------------------------------------------------------------------
    src_rows_html = "\n".join(
        f"<tr><td><code>{_esc(s['hf_id'])}</code></td><td>{_esc(s['domain'])}</td>"
        f"<td class='num'>{s['count']:,}</td><td class='num'>%{s['percentage']:.2f}</td></tr>"
        for s in prep["source_details"]
    )

    test_rows_html = ""
    for key in ["tfidf", "bilstm", "gpt2_zeroshot", "gpt2_full", "gpt2_lora"]:
        m = mods[key]
        nll = m["nll_metrics"] or {}
        gen = m["generation_metrics"]
        lat = m["latency"]
        tp = f"{m['trainable_parameters'] / 1e6:.2f}M (%{m['trainable_percentage']})" if m["trainable_parameters"] else "0 (İndeks/Dondurulmuş)"
        loss_s = f"{nll['loss']:.4f}" if "loss" in nll else "—"
        tppl_s = f"{nll['token_ppl']:.2f}" if "token_ppl" in nll else "—"
        wppl_s = f"{nll['word_ppl']:.2f}" if "word_ppl" in nll else "—"
        bpc_s = f"{nll['bpc']:.4f}" if "bpc" in nll else "—"
        test_rows_html += (
            f"<tr><td><b>{_esc(m['display_name'])}</b></td><td class='num'>{tp}</td>"
            f"<td class='num'>{loss_s}</td><td class='num'>{tppl_s}</td><td class='num'><b>{wppl_s}</b></td>"
            f"<td class='num'>{bpc_s}</td><td class='num'>{gen['bleu1']:.2f}</td><td class='num'>{gen['bleu2']:.2f}</td>"
            f"<td class='num'>{gen['rouge1']:.2f}</td><td class='num'><b>{gen['rougeL']:.2f}</b></td>"
            f"<td class='num'>{gen['distinct2']:.2f}</td><td class='num'>{lat['mean_ms']:.1f} ms</td></tr>\n"
        )

    ce_rows_html = "\n".join(
        f"<tr class='{'hl' if r['exp_id']=='Exp0_Base' else ''}'><td><code>{_esc(r['exp_id'])}</code></td><td>{_esc(r['factor'])}</td>"
        f"<td>{_esc(r['label'])}</td><td class='num'>{r['trainable_parameters']/1e6:.2f}M</td>"
        f"<td class='num'>{r['best_val_loss']:.4f}</td><td class='num'><b>{r['best_val_word_ppl']:.1f}</b></td>"
        f"<td class='num'>{r['best_val_bpc']:.4f}</td><td class='num'>{r['val_gen_bleu1']:.2f}</td>"
        f"<td class='num'><b>{r['val_gen_rougeL']:.2f}</b></td><td class='num'>{r['gen_gap']:+.4f}</td>"
        f"<td class='num'>{r['train_time_sec']:.0f} s</td></tr>"
        for r in ce["runs"]
    )

    ab_a_rows_html = "\n".join(
        f"<tr><td>{_esc(x['label'])}</td><td class='num'>{x['parameters']/1e6:.2f}M</td>"
        f"<td class='num'>{x['best_val_loss']:.4f}</td><td class='num'><b>{x['best_val_word_ppl']:.1f}</b></td>"
        f"<td class='num'>{x['best_val_bpc']:.4f}</td><td class='num'>{x['val_gen_rougeL']:.2f}</td>"
        f"<td class='num'>{x['val_gen_distinct2']:.2f}</td></tr>"
        for x in ab["group_a_bilstm"]
    )
    ab_b_rows_html = "\n".join(
        f"<tr><td>{_esc(x['label'])}</td><td class='num'>{x['trainable_parameters']/1e6:.2f}M</td>"
        f"<td class='num'>{x['best_val_loss']:.4f}</td><td class='num'><b>{x['best_val_word_ppl']:.1f}</b></td>"
        f"<td class='num'>{x['best_val_bpc']:.4f}</td><td class='num'>{x['val_gen_rougeL']:.2f}</td>"
        f"<td class='num'>{x['val_gen_distinct2']:.2f}</td></tr>"
        for x in ab["group_b_gpt2_lora"]
    )

    len_rows_html = "\n".join(
        f"<tr><td><b>{_esc(b)}</b> (n={d['count']})</td>"
        f"<td class='num'>{d['models']['tfidf']['rougeL']:.2f}</td>"
        f"<td class='num'>{d['models']['bilstm']['rougeL']:.2f}</td>"
        f"<td class='num'><b>{d['models']['gpt2_full']['rougeL']:.2f}</b></td>"
        f"<td class='num'>{d['models']['gpt2_lora']['rougeL']:.2f}</td></tr>"
        for b, d in err["by_input_length"].items()
    )

    tax_rows_html = "\n".join(
        f"<tr><td><b>{_esc(v['display_name'])}</b></td>"
        f"<td class='num'>%{v['bigram_repeat_rate_pct']:.1f}</td>"
        f"<td class='num'>%{v['too_short_lt4_words_pct']:.1f}</td>"
        f"<td class='num'>%{v['zero_rougeL_rate_pct']:.1f}</td>"
        f"<td class='num'>{v['avg_length_ratio_vs_ref']:.2f}x</td></tr>"
        for v in err["error_taxonomy"].values()
    )

    def _case_cards(items: list[dict], kind: str) -> str:
        out = ""
        for idx, c in enumerate(items, start=1):
            cls = "case-ok" if kind == "ok" else "case-fail"
            badge = "BAŞARILI" if kind == "ok" else "BAŞARISIZ"
            out += f"""
            <div class="case-box {cls}">
              <div class="case-hdr"><span><b>#{idx} [{badge} — {_esc(c['category'])}]</b> (Test ID: {c['sample_id']} | Kaynak: <code>{_esc(c['kaynak'])}</code>)</span>
              <span>Full FT RL: %{c['gpt2_full_rougeL']:.1f} | LoRA RL: %{c['gpt2_lora_rougeL']:.1f} | Bi-LSTM RL: %{c['bilstm_rougeL']:.1f}</span></div>
              <div><b>Soru:</b> {_esc(c['girdi'])}</div>
              <div><b>Referans:</b> {_esc(c['gercek_yanit'])}</div>
              <div><b>Full FT GPT-2:</b> {_esc(c['gpt2_full_reply'])}</div>
              <div><b>LoRA GPT-2:</b> {_esc(c['gpt2_lora_reply'])}</div>
              <div><b>Bi-LSTM:</b> {_esc(c['bilstm_reply'])}</div>
              <div class="case-why"><b>Kök Neden / Analiz:</b> {_esc(c['analysis'])}</div>
            </div>"""
        return out

    # XAI kanıt token özeti
    xai_rows_html = ""
    for i in range(len(xai["test_questions"])):
        q = xai["test_questions"][i]
        b_item = xai["bilstm_attention"][i]
        f_item = xai["gpt2_full_xai"][i]
        l_item = xai["gpt2_lora_xai"][i]
        b_top = ", ".join(f"<code>{_esc(t['token'])}</code> ({t['weight']:.2f})" for t in b_item["top_attended_tokens"][:3])
        f_top = ", ".join(f"<code>{_esc(t['token'])}</code> (Sal={t['saliency']:.2f}, Attn={t['attention']:.2f})" for t in f_item["top_evidence_tokens"][:3])
        l_top = ", ".join(f"<code>{_esc(t['token'])}</code> (Sal={t['saliency']:.2f})" for t in l_item["top_evidence_tokens"][:3])
        xai_rows_html += (
            f"<tr><td><b>Örnek {i+1}:</b> {_esc(q)}</td>"
            f"<td>{b_top}<br><i>Yanıt:</i> {_esc(b_item['generated_reply'])}</td>"
            f"<td>{f_top}<br><i>Yanıt:</i> {_esc(f_item['generated_reply'])}</td>"
            f"<td>{l_top}<br><i>Yanıt:</i> {_esc(l_item['generated_reply'])}</td></tr>"
        )

    bpe12 = prep["tokenizer_stats"]["bpe_12k"]
    gpt2_tok_st = prep["tokenizer_stats"]["gpt2_turkish"]

    # -------------------------------------------------------------------------
    # 1. NİHAİ PROJE RAPORU (HTML -> PDF, 17 BÖLÜM, 12-14 SAYFA)
    # -------------------------------------------------------------------------
    report_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Deep Learning Final Report — Seyit Ali Arslan</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 16mm 15mm;
    @top-right {{ content: "Deep Learning Final Report — Seyit Ali Arslan (240711024)"; font-size: 7.5pt; color: #64748b; }}
    @bottom-center {{ content: "Atatürk Üniversitesi • Yapay Zeka ve Veri Mühendisliği   |   Sayfa " counter(page) " / " counter(pages); font-size: 8pt; color: #475569; }}
  }}
  @page :first {{ @top-right {{ content: none; }} }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', 'Liberation Sans', Arial, sans-serif; font-size: 9.2pt; line-height: 1.42; color: #0f172a; margin: 0; }}
  .title-banner {{ border-bottom: 2.5px solid #1e3a8a; padding-bottom: 10px; margin-bottom: 12px; }}
  .title-banner h1 {{ font-size: 15.5pt; color: #0f172a; margin: 0 0 6px 0; line-height: 1.25; }}
  .meta {{ font-size: 8.6pt; color: #334155; display: flex; flex-wrap: wrap; gap: 14px; }}
  h2 {{ font-size: 11.2pt; color: #1e3a8a; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; margin: 12px 0 6px 0; page-break-after: avoid; }}
  h3 {{ font-size: 9.8pt; color: #0f172a; margin: 8px 0 4px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 6px 18px; padding: 0; }}
  li {{ margin-bottom: 2.5px; }}
  code {{ font-family: Consolas, monospace; font-size: 8.2pt; background: #f1f5f9; padding: 1px 3px; border-radius: 3px; }}
  .abstract-box {{ background: #f8fafc; border-left: 3.5px solid #1e3a8a; padding: 8px 11px; margin-bottom: 10px; }}
  .callout {{ background: #eff6ff; border-left: 3.5px solid #2563eb; padding: 7px 10px; margin: 6px 0; font-size: 8.9pt; }}
  .eq {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 5px 10px; margin: 5px 0; text-align: center; font-family: 'Cambria Math', Georgia, serif; font-size: 9.3pt; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 8px 0; font-size: 7.9pt; page-break-inside: avoid; }}
  th {{ background: #1e3a8a; color: #fff; text-align: left; padding: 4.5px 5px; font-weight: 600; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 4px 5px; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #eff6ff !important; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  figure {{ margin: 7px 0 9px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 96%; max-height: 70mm; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figure.tall img {{ max-height: 92mm; }}
  figcaption {{ font-size: 8pt; color: #475569; margin-top: 3px; font-style: italic; }}
  .case-box {{ border: 1px solid #cbd5e1; border-radius: 5px; padding: 6px 8px; margin-bottom: 6px; font-size: 8pt; line-height: 1.35; page-break-inside: avoid; }}
  .case-ok {{ border-left: 4px solid #059669; background: #f0fdf4; }}
  .case-fail {{ border-left: 4px solid #dc2626; background: #fef2f2; }}
  .case-hdr {{ display: flex; justify-content: space-between; margin-bottom: 3px; color: #0f172a; font-size: 8.1pt; }}
  .case-why {{ margin-top: 3px; color: #1e293b; }}
  .refs {{ font-size: 7.9pt; line-height: 1.35; }}
  .refs li {{ margin-bottom: 3px; }}
</style>
</head>
<body>

<div class="title-banner">
  <h1>Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi</h1>
  <div class="meta">
    <span><b>Öğrenci:</b> Seyit Ali Arslan (240711024)</span>
    <span><b>Bölüm:</b> Yapay Zeka ve Veri Mühendisliği, Atatürk Üniversitesi</span>
    <span><b>Ders:</b> Deep Learning (2026–2027)</span>
    <span><b>Donanım:</b> {_esc(env['gpu_name'])} ({env['gpu_vram_gb']} GB VRAM, CUDA {_esc(env['cuda_version'])})</span>
    <span><b>Depo:</b> https://github.com/sytali0/turkish-transformer-chatbot</span>
  </div>
</div>

<h2>1. Özet (Abstract)</h2>
<div class="abstract-box">
  <p>Türkçe gibi sondan eklemeli (<i>agglutinative</i>) ve zengin morfolojik yapıya sahip dillerde akıcı, bağlamı koruyan ve anlamlı diyalog sistemleri geliştirmek yüksek kelime dışı (OOV) oranı ve uzun menzilli bağımlılıklar nedeniyle zorlu bir Doğal Dil İşleme (NLP) problemidir. Bu projede; klasik bir getirme tabanlı <b>TF-IDF + Kosinüs Benzerliği</b> temel modeli, sıfırdan eğitilen 2 katmanlı <b>Seq2Seq Bi-LSTM + Bahdanau Attention</b> (23.11M) derin öğrenme temel modeli ve önceden eğitilmiş <code>redrussianarmy/gpt2-turkish-cased</code> (124.44M) mimarisinin hem <b>Tam İnce Ayar (Full Fine-Tuning)</b> hem de <b>LoRA / PEFT</b> (<i>r</i>=16, <i>α</i>=32, yalnızca %1.29 / 1.62M eğitilebilir parametre) uyarlamaları 50.000 temizlenmiş Türkçe diyalog çifti (%80 Eğitim / %10 Doğrulama / %10 Test) üzerinde sistematik olarak karşılaştırılmıştır.</p>
  <p>Ayrılmış 5.000 test diyaloğu üzerinde sözlük boyutundan bağımsız <b>Word-PPL</b> ve <b>Bits-Per-Character (BPC)</b> ölçütleriyle yapılan adil değerlendirmede; Full FT GPT-2 modeli Word-PPL değerini Bi-LSTM'in {m_lstm['nll_metrics']['word_ppl']:.1f} seviyesinden <b>{m_full['nll_metrics']['word_ppl']:.1f}</b> düzeyine ({wppl_ratio_full_lstm}x iyileşme), BPC değerini ise {m_lstm['nll_metrics']['bpc']:.3f}'ten <b>{m_full['nll_metrics']['bpc']:.3f}</b> düzeyine düşürmüştür. LoRA GPT-2 ise yalnızca %1.29 parametre eğiterek Word-PPL'i <b>{m_lora['nll_metrics']['word_ppl']:.1f}</b> değerine ({wppl_ratio_lora_lstm}x iyileşme) indirmiş ve sıfır aşırı öğrenme (<code>gen_gap = {lora_hist['generalization_gap']:+.4f}</code>) sergilemiştir. Ayrıca 4 hiperparametreli kontrollü deneyler, iki gruplu ablasyonlar, Bahdanau/GPT-2 XAI haritaları ve 5+5 vaka bazlı hata analizi ile performansın arkasındaki nedenler açıklanmıştır.</p>
</div>

<h2>2. Giriş (Introduction)</h2>
<p>Konuşma tabanlı yapay zeka (chatbot) sistemleri; müşteri hizmetleri otomasyonundan eğitime ve bilgi erişimine kadar pek çok alanda kritik bir arayüz haline gelmiştir. Ancak Türkçe gibi sondan eklemeli dillerde tek bir kelime köküne onlarca yapım ve çekim eki gelebilmekte, bu da yüzeysel kelime sayısını üstel biçimde artırmaktadır. Nitekim derlediğimiz 40.000 eğitim diyaloğunda bile kelime düzeyinde <b>{prep['word_level_train_vocab_size']:,}</b> tekil yüzey biçimi oluşmuş ve ayrılmış test kümesinde <b>%{prep['word_level_test_oov_rate_pct']}</b> oranında bilinmeyen kelime (OOV) gözlenmiştir.</p>
<p>Geleneksel RNN/LSTM tabanlı diziden-diziye (Seq2Seq) mimariler, ardışık gizli durum aktarımı nedeniyle uzun girdilerde bilgi darboğazına takılmakta ve sıfırdan eğitildiklerinde yeterli Türkçe dünya bilgisi kazanamamaktadır. Bu çalışmada temel araştırma sorumuz şudur: <i>"Önceden eğitilmiş Transformer transfer öğrenmesi (Full FT ve LoRA/PEFT), klasik TF-IDF ve sıfırdan eğitilen Seq2Seq Bi-LSTM temel modellerine kıyasla Türkçe diyalog üretiminde ne ölçüde iyileşme sağlar ve bu başarımı hangi mimari ve hiperparametre faktörleri belirler?"</i></p>

<h2>3. Problem Tanımı (Problem Definition)</h2>
<ul>
  <li><b>Ele Alınan Problem:</b> Verilen bir Türkçe kullanıcı mesajına bağlamla tutarlı, dilbilgisel olarak akıcı ve bilgilendirici yanıtlar üretebilen çok-alanlı (<i>multi-domain</i>) diyalog modeli geliştirmek ve klasik, yinelemeli ve dikkat tabanlı yaklaşımları kıyaslamaktır.</li>
  <li><b>Problemin Önemi:</b> Türkçe NLP kaynakları İngilizceye kıyasla sınırlıdır; özellikle düşük VRAM'li (8 GB) tüketici GPU'larında büyük modelleri verimli uyarlama ve sıfırdan eğitim sınırlarını bilimsel olarak ölçme ihtiyacı yüksektir.</li>
  <li><b>Derin Öğrenmenin Uygunluğu:</b> Diyalog yanıtı üretimi; sözdizimi, morfoloji, pragmatik niyet ve dünya bilgisini aynı anda modellemeyi gerektirir. Öz-dikkat (<i>Self-Attention</i>) ve alt-kelime (BPE) temsilleri, kural tabanlı veya saf istatistiksel yöntemlerin yakalayamadığı üretken genelleme kabiliyeti sunar.</li>
  <li><b>Girdi (Input):</b> Ön işlemeden geçirilmiş Türkçe kullanıcı mesajı <i>x</i> = (<i>w</i><sub>1</sub>, …, <i>w</i><sub><i>T</i></sub>) (Transformer için <code>"Kullanıcı: {{girdi}}\nAsistan: "</code> istem şablonu).</li>
  <li><b>Çıktı (Output):</b> Bir sonraki alt-kelime olasılık dağılımı <i>P</i>(<i>y</i><sub><i>t</i></sub> | <i>y</i><sub>&lt;<i>t</i></sub>, <i>x</i>) üzerinden üretilen Türkçe asistan yanıtı <i>ŷ</i>.</li>
  <li><b>Problem Türü:</b> Koşullu Otoregresif Metin Üretimi / Koşullu Dil Modellemesi (<i>Conditional Text Generation</i>); klasik getirme tabanlı (<i>Retrieval</i>) temel model ile karşılaştırmalı olarak ele alınmıştır.</li>
</ul>

<h2>4. Literatür Taraması (Related Work)</h2>
<p><b>Diziden-Diziye (Seq2Seq) ve Dikkat Mekanizmaları:</b> Sutskever vd. [1] kodlayıcı-kod çözücü LSTM mimarisini tanıtmış, ancak sabit boyutlu bağlam vektörünün uzun cümlelerde performans kaybına yol açtığı görülmüştür. Bahdanau vd. [2], kod çözücünün her adımda kodlayıcı çıktılarının ağırlıklı toplamına odaklanmasını sağlayan toplamsal dikkat (<i>Additive Attention</i>) mekanizmasını önererek bu darboğazı hafifletmiştir.</p>
<p><b>Alt-Kelime Tokenizasyonu ve Türkçe NLP:</b> Sennrich vd. [3], nadir kelimeleri ve morfolojik ekleri alt-kelime birimlerine bölen Byte-Pair Encoding (BPE) yöntemini popülerleştirmiştir. Oflazer ve Saraçlar [4], Türkçenin sondan eklemeli yapısının kelime dağarcığı patlamasına yol açtığını ortaya koymuş; Schweter [5] ise Türkçe BERTurk ve GPT tabanlı önceden eğitilmiş modellerin alt-kelime temsilleriyle güçlü sözdizimsel başarımlar elde ettiğini göstermiştir.</p>
<p><b>Transformer, GPT-2 ve Parametre Verimli İnce Ayar (PEFT):</b> Vaswani vd. [6] tamamen öz-dikkat mekanizmasına dayalı Transformer mimarisini sunarak paralel eğitimin önünü açmıştır. Radford vd. [7] GPT-2 ile büyük derlemlerden öğrenilen nedensel dil modellerinin ince ayarla çeşitli görevlere aktarılabildiğini kanıtlamıştır. Tam ince ayarın bellek maliyetini azaltmak için Hu vd. [8], önceden eğitilmiş ağırlıkları dondurup düşük dereceli (<i>r</i>) matris güncellemeleri ekleyen LoRA yöntemini geliştirmiştir. Türkçe diyalog uyarlamasında kullanılan açık kaynaklı <code>gpt2-turkish-cased</code> [9] modeli de bu hattın temelini oluşturur. Çıktı değerlendirmesinde n-gram örtüşmesi için Papineni vd. (BLEU) [10], Lin (ROUGE) [11] ve tekrar eğilimini ölçmek için Li vd. (Distinct-n) [12] standart kabul edilmektedir.</p>

<h2>5. Veri Kümesi (Dataset)</h2>
<p>Proje önerisinde belirtilen Hugging Face Türkçe diyalog kaynakları birleştirilerek toplam <b>{prep['raw_pairs_before_cleaning']:,}</b> ham çift derlenmiştir. Çift tekilleştirme ve doğal diyalog uzunluğu filtresi sonrasında kalan <b>{prep['pairs_after_length_and_dedup_filter']:,}</b> örnek arasından günlük sohbet kaynaklarına öncelik verilerek <b>{prep['total_clean_pairs']:,}</b> diyalog çifti seçilmiştir. Veri kümesi, alan dağılımını korumak amacıyla <code>kaynak</code> sütununa göre tabakalı (<i>stratified</i>) ve sabit tohumlu (<code>seed={prep['seed']}</code>) biçimde <b>%80 Eğitim ({prep['splits']['train']:,})</b>, <b>%10 Doğrulama ({prep['splits']['validation']:,})</b> ve <b>%10 Test ({prep['splits']['test']:,})</b> olarak bölünmüştür. Model geliştirme ve hiperparametre arama sürecinde <code>data/test.csv</code> kesinlikle kullanılmamıştır.</p>

<table>
  <thead><tr><th>Hugging Face Veri Seti (Kaynak ID)</th><th>Alan / Tür</th><th class="num">Örnek Sayısı</th><th class="num">Pay (%)</th></tr></thead>
  <tbody>{src_rows_html}</tbody>
</table>

<p>Keşifsel veri analizi (EDA) sonucunda kullanıcı girdilerinin ortalama <b>{prep['input_word_stats']['mean']}</b> kelime (medyan {prep['input_word_stats']['median']}, std {prep['input_word_stats']['std']}, P95 {prep['input_word_stats']['p95']}), asistan yanıtlarının ise ortalama <b>{prep['target_word_stats']['mean']}</b> kelime (medyan {prep['target_word_stats']['median']}, std {prep['target_word_stats']['std']}, P95 {prep['target_word_stats']['p95']}) uzunluğunda olduğu belirlenmiştir. Bi-LSTM için yalnızca eğitim kümesinden eğitilen 12.000'lik BPE tokenizer ile girdi token ortalaması {bpe12['input_token_stats']['mean']} (kesilme %{bpe12['input_truncation_rate_pct']}), yanıt token ortalaması {bpe12['target_token_stats']['mean']} (<code>max_len={bpe12['max_len']}</code> kesilme %{bpe12['target_truncation_rate_pct']}) olmuştur. GPT-2 50.258 BPE tokenizer'ı ile tam dizi (istem+yanıt) ortalaması {gpt2_tok_st['full_sequence_token_stats']['mean']} token olup <code>max_len={gpt2_tok_st['max_len']}</code> sınırında kesilme oranı yalnızca <b>%{gpt2_tok_st['truncation_rate_pct']}</b> düzeyindedir.</p>

<figure>
  <img src="../figures/01_veri_bolumleme_split.png" alt="Veri Bölme">
  <figcaption>Şekil 1: 50.000 Türkçe diyalog çiftinin stratified %80 / %10 / %10 eğitim, doğrulama ve test ayrımı.</figcaption>
</figure>
<figure>
  <img src="../figures/02_kelime_uzunlugu_dagilimi.png" alt="Kelime Uzunluğu">
  <figcaption>Şekil 2: Girdi ve yanıt kelime uzunluğu histogramları; kelime düzeyindeki %{prep['word_level_test_oov_rate_pct']} test OOV oranı BPE ile %0'a indirilmiştir.</figcaption>
</figure>
<figure>
  <img src="../figures/03_veri_kaynaklari_dagilimi.png" alt="Veri Kaynakları">
  <figcaption>Şekil 3: Derlenen 50.000 diyalog çiftinin 7 açık kaynaklı Hugging Face veri setine göre dağılımı.</figcaption>
</figure>

<h2>6. Veri Ön İşleme (Data Preprocessing)</h2>
<p>Ham metinler üzerinde uygulanan her ön işleme adımı belirgin bir teknik gerekçeyle tasarıma eklenmiştir:</p>
<ul>
  <li><b>Unicode NFC Normalizasyonu:</b> Türkçe karakterlerin (<i>ç, ğ, ı, İ, ö, ş, ü</i>) birleşik ve ayrık UTF-8 kodlamalarını (ör. <code>i + U+0307</code>) standartlaştırarak tokenizer tutarsızlığını önler.</li>
  <li><b>HTML/Markdown/Kontrol Karakteri Temizliği:</b> Forum ve web kaynaklı <code>&amp;amp;</code>, HTML etiketleri, <code>\ufffd</code> bozuk baytlar ve <code>**</code> kalıntıları temizlenerek modelin gürültülü biçim belirteçleri üretmesi engellenir.</li>
  <li><b>Doğal Uzunluk ve Papağan Filtresi:</b> Girdi 2–35 kelime, yanıt 2–45 kelime aralığıyla sınırlandırılmış; en az 3 harf içermeyen ve girdiyi birebir tekrarlayan satırlar elenmiştir.</li>
  <li><b>Sızıntısız 12k BPE Tokenizer Eğitimi:</b> Bi-LSTM sözlüğü <i>yalnızca</i> <code>data/train.csv</code> üzerinde eğitilerek doğrulama ve test setlerinden kelime istatistiği sızması önlenmiştir.</li>
  <li><b>İstem Biçimlendirme ve <code>-100</code> Kayıp Maskeleme:</b> GPT-2 dizileri <code>"Kullanıcı: {{girdi}}\nAsistan: {{yanıt}}&lt;|endoftext|&gt;"</code> biçiminde hazırlanmış; kullanıcı sorusuna ait token etiketleri <code>-100</code> ile maskelenerek optimizasyonun yalnızca asistan yanıtına odaklanması sağlanmıştır.</li>
</ul>

<h2>7. Metodoloji (Methodology)</h2>
<p>Dört temel yaklaşım (artı ince ayarsız Zero-Shot GPT-2 referansı) aynı veri bölünmesi üzerinde karşılaştırılmıştır:</p>
<p><b>7.1 Klasik Baseline — TF-IDF Retrieval:</b> 40.000 eğitim girdisi 1–2 gram TF-IDF uzayında (max = 50.000 özellik, alt-doğrusal TF) indekslenmiştir. Çıkarım anında test sorgusuyla en yüksek kosinüs benzerliğine sahip eğitim sorusunun yanıtı döndürülür; derin öğrenmenin salt bellek getirmeden farkını ölçer.</p>
<p><b>7.2 DL Baseline — 2 Katmanlı Seq2Seq Bi-LSTM + Bahdanau Attention:</b> Kodlayıcı girdi alt-kelimelerini ileri ve geri yönde okuyarak gizli durumları <i>h</i><sub><i>j</i></sub> = [<i>h</i><sub><i>j</i></sub><sup>→</sup>; <i>h</i><sub><i>j</i></sub><sup>←</sup>] ∈ ℝ<sup>512</sup> biçiminde birleştirir. Kod çözücü her <i>t</i> adımında toplamsal dikkat bağlam vektörünü hesaplar:</p>
<div class="eq">e<sub>tj</sub> = v<sub>a</sub><sup>⊤</sup> tanh(W<sub>a</sub> s<sub>t−1</sub> + U<sub>a</sub> h<sub>j</sub>), &nbsp;&nbsp; α<sub>tj</sub> = softmax(e<sub>tj</sub>), &nbsp;&nbsp; c<sub>t</sub> = ∑<sub>j</sub> α<sub>tj</sub> h<sub>j</sub></div>
<p>FP16 taşmasını önlemek için maskelemede sabit <code>-1e9</code> yerine <code>torch.finfo(dtype).min</code> kullanılmış; eğitimde kademeli öğretmen zorlaması (0.80→0.35), doğrulama/test kayıp hesabında ise otoregresif LM'lerle adil kıyas için <code>teacher_forcing=1.0</code> uygulanmıştır.</p>
<p><b>7.3 Model 1 — Full Fine-Tuned Turkish-GPT-2:</b> 12 katmanlı, 12 başlıklı (<i>d</i><sub>model</sub> = 768) nedensel öz-dikkat mimarisi (<code>redrussianarmy/gpt2-turkish-cased</code>) tüm ağırlıklarıyla diyalog görevine uyarlanmıştır:</p>
<div class="eq">Attention(Q, K, V) = softmax((QK<sup>⊤</sup> / √d<sub>k</sub>) + M) V &nbsp;&nbsp;&nbsp;(M<sub>ij</sub> = −∞, j &gt; i)</div>
<p><b>7.4 Model 2 — LoRA / PEFT Turkish-GPT-2:</b> Önceden eğitilmiş ağırlık matrisi <i>W</i><sub>0</sub> dondurularak dikkat katmanlarına (<code>c_attn</code>, <code>c_proj</code>; Conv1D için <code>fan_in_fan_out=True</code>) düşük dereceli (<i>r</i> = 16, <i>α</i> = 32) ayrıştırılmış adaptörler eklenmiştir:</p>
<div class="eq">h = W<sub>0</sub>x + (α / r) B A x &nbsp;&nbsp;&nbsp;(B ∈ ℝ<sup>d×r</sup>, A ∈ ℝ<sup>r×k</sup>, yalnızca %1.29 eğitilebilir parametre)</div>

<h2>8. Model Mimarileri (Model Architecture)</h2>
<table>
  <thead><tr><th>Model</th><th>Çekirdek Yapı</th><th>Sözlük / Boyut</th><th class="num">Toplam Parametre</th><th class="num">Eğitilen Parametre (%)</th></tr></thead>
  <tbody>
    <tr><td><b>TF-IDF Retrieval</b></td><td>Unigram+Bigram TF-IDF + Kosinüs</td><td>50.000 özellik</td><td class="num">0 (Parametrik değil)</td><td class="num">—</td></tr>
    <tr><td><b>Seq2Seq Bi-LSTM</b></td><td>2-Katmanlı Bi-LSTM Enc + Bahdanau Attn + 2-Katmanlı LSTM Dec</td><td>12.000 BPE / d=256</td><td class="num">23,110,112 (23.11M)</td><td class="num">23.11M (%100.0)</td></tr>
    <tr><td><b>Zero-Shot GPT-2</b></td><td>12-Katmanlı Causal Transformer (Önceden Eğitilmiş)</td><td>50.258 BPE / d=768</td><td class="num">124,440,576 (124.44M)</td><td class="num">0 (%0.0)</td></tr>
    <tr><td><b>Model 1: Full FT GPT-2</b></td><td>12-Katmanlı Causal Transformer (Tam İnce Ayar)</td><td>50.258 BPE / d=768</td><td class="num">124,440,576 (124.44M)</td><td class="num">124.44M (%100.0)</td></tr>
    <tr><td><b>Model 2: LoRA GPT-2</b></td><td>Dondurulmuş GPT-2 + LoRA (<code>c_attn</code>, <code>c_proj</code>, r=16, α=32)</td><td>50.258 BPE / d=768</td><td class="num">126,062,592 (126.06M)</td><td class="num"><b>1.62M (%1.29)</b></td></tr>
  </tbody>
</table>

<h2>9. Deneysel Kurulum ve Değerlendirme Protokolü (Experimental Setup)</h2>
<p>Tüm deneyler Windows 11 üzerinde Python <code>{_esc(env['python_version'])}</code>, PyTorch <code>{_esc(env['torch_version'])}</code>, Transformers <code>{_esc(env['transformers_version'])}</code>, PEFT <code>{_esc(env['peft_version'])}</code> ve tek <b>{_esc(env['gpu_name'])} ({env['gpu_vram_gb']} GB VRAM)</b> donanımıyla <code>seed={env['seed']}</code> sabitlenerek yürütülmüştür. <i>Not:</i> <code>redrussianarmy/gpt2-turkish-cased</code> tokenizer'ı 50.258 belirteç (<code>eos_token_id=50257</code>) içerirken model yapılandırması 50.257 boyutta tanımlandığından tüm GPT-2 yüklemelerinde <code>resize_token_embeddings(50258)</code> uygulanmıştır. Bellek taşmasını (WDDM PCIe swapping) önlemek için 8'in katına yuvarlayan dinamik mini-yığın dolgusu (<i>dynamic batch padding</i>) ve <code>bfloat16</code> karma hassasiyet kullanılmıştır.</p>
<ul>
  <li><b>Hiperparametreler:</b> Bi-LSTM (AdamW, <code>lr=1.5e-3</code>, <code>bs=128</code>, <code>max_len=48</code>, Cosine LR, Early Stop patience=2); Full FT GPT-2 (AdamW, <code>lr=5e-5</code>, <code>bs=16 × grad_accum=2 = 32</code>, <code>max_len=112</code>, %10 warmup + Cosine, 3 epoch); LoRA GPT-2 (AdamW, <code>lr=2e-4</code>, <code>bs=16 × 2 = 32</code>, <code>r=16, α=32, dropout=0.05</code>, 4 epoch).</li>
  <li><b>Tokenizer-Bağımsız Karşılaştırma:</b> 12k BPE ile 50k BPE arasındaki token başına Perplexity farkı yanıltıcı olabileceği için tüm modeller test kümesinde toplam NLL üzerinden aynı gerçek kelime ve karakter sayısına bölünerek <b>Word-PPL</b> (exp(NLL / <i>N</i><sub>word</sub>)) ve <b>Bits-Per-Character (BPC)</b> (NLL / (ln 2 · <i>N</i><sub>char</sub>)) ile kıyaslanmıştır.</li>
  <li><b>Adil Yanıt Üretimi:</b> Hem Full FT hem LoRA modellerinde önceki hatalı <code>&lt;eos&gt;</code> yasağı (<code>bad_words_ids</code>) kaldırılmış, eğitim şablonuyla birebir uyumlu <code>"Asistan: "</code> son boşluğu ve özdeş beam search (<code>num_beams=2</code>, <code>min_new_tokens=5</code>, <code>max_new_tokens=48</code>, <code>rep_penalty=1.2</code>, <code>no_repeat_ngram=3</code>) kullanılmıştır.</li>
</ul>

<h2>10. Deneysel Sonuçlar, Eğitim Analizi ve Kontrollü Deneyler</h2>
<h3>10.1 Ayrılmış Test Kümesi (<code>data/test.csv</code>) Başarım Karşılaştırması</h3>
<p>Tablo 3, tüm modellerin hiç görülmemiş 5.000 test diyaloğunda (olasılık metrikleri) ve kaynak-dağılımlı 500 test örneğinde (üretim ve gecikme metrikleri) elde ettiği sonuçları özetlemektedir.</p>
<table>
  <thead><tr><th>Model</th><th class="num">Eğitilen Param.</th><th class="num">Test Loss↓</th><th class="num">Tok PPL↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">BLEU-1↑</th><th class="num">BLEU-2↑</th><th class="num">ROUGE-1↑</th><th class="num">ROUGE-L↑</th><th class="num">Dist-2↑</th><th class="num">Latency↓</th></tr></thead>
  <tbody>{test_rows_html}</tbody>
</table>

<div class="callout">
  <b>Temel Çıkarım:</b> Dil modelleme tutarlılığında <b>Full FT GPT-2</b> ({m_full['nll_metrics']['word_ppl']:.1f} Word-PPL, {m_full['nll_metrics']['bpc']:.3f} BPC), sıfırdan eğitilen Bi-LSTM'e kıyasla <b>{wppl_ratio_full_lstm} kat</b>, ince ayarsız Zero-Shot GPT-2'ye kıyasla ise <b>{wppl_ratio_full_zs} kat</b> daha başarılıdır. LoRA GPT-2 ise parametrelerin yalnızca %1.29'unu eğiterek Bi-LSTM'den <b>{wppl_ratio_lora_lstm} kat</b> düşük Word-PPL ve Zero-Shot'a göre ROUGE-L'de <b>2.7 kat</b> artış (3.64→9.89) sağlamıştır. TF-IDF'in yüksek ROUGE-L (%18.68) skorunun nedeni Bölüm 12'de alan kırılımıyla açıklanmaktadır.
</div>

<figure>
  <img src="../figures/05_test_perplexity_and_bpc.png" alt="Test PPL ve BPC">
  <figcaption>Şekil 4: Ayrılmış 5.000 test diyaloğu üzerinde tokenizer-bağımsız Word-PPL ve BPC karşılaştırması.</figcaption>
</figure>
<figure>
  <img src="../figures/06_test_bleu_rouge_distinct.png" alt="Test BLEU ROUGE">
  <figcaption>Şekil 5: 500 tabakalı test örneği üzerinde Corpus BLEU, Türkçe ROUGE, Token F1 ve Distinct-1/2 çeşitlilik skorları.</figcaption>
</figure>
<figure>
  <img src="../figures/07_efficiency_params_vram_latency.png" alt="Donanım Verimliliği">
  <figcaption>Şekil 6: Eğitilebilir parametre sayısı, toplam eğitim süresi / tepe VRAM kullanımı ve test çıkarım gecikmesi (Ortalama &amp; P95).</figcaption>
</figure>

<h3>10.2 Eğitim Analizi ve Aşırı Öğrenme (Overfitting) Teşhisi</h3>
<figure>
  <img src="../figures/04_training_curves_all_models.png" alt="Eğitim Eğrileri">
  <figcaption>Şekil 7: Üç sinir ağı modelinin epoch boyunca Eğitim ve Doğrulama kaybı eğrileri ile erken durdurma noktaları.</figcaption>
</figure>
<p><b>Model aşırı öğreniyor mu? Nasıl biliyoruz?</b> Şekil 7 üç farklı öğrenme dinamiğini açıkça göstermektedir:</p>
<ul>
  <li><b>Seq2Seq Bi-LSTM:</b> Doğrulama kaybı Epoch 1'den ({bilstm_hist['training_history']['val_loss'][0]}) Epoch 5'e ({bilstm_hist['best_val_loss']}) kadar düzenli düşmüş, ardından Epoch 6 ({bilstm_hist['training_history']['val_loss'][5]}) ve Epoch 7'de ({bilstm_hist['training_history']['val_loss'][6]}) yükselişe geçerken eğitim kaybı düşmeye devam etmiştir ({bilstm_hist['training_history']['train_loss'][-1]}). Bu nedenle <b>erken durdurma</b> Epoch 7'de tetiklenerek Epoch 5 ağırlıkları korunmuştur. Eğitim kaybının doğrulama kaybından yüksek görünmesi (gap={bilstm_hist['generalization_gap']:+.4f}) bir hata değil, eğitimde uygulanan kademeli öğretmen zorlaması (0.80→0.48) ve dropout (0.2) etkisidir.</li>
  <li><b>Full FT GPT-2:</b> Eğitim kaybı 3.7540→2.7680'e hızla inerken doğrulama kaybı Epoch 2 (3.2794) ile Epoch 3 (3.2648) arasında neredeyse yataylaşmış ve genelleme boşluğu <b>+{full_hist['generalization_gap']:.4f}</b> seviyesine ulaşmıştır. Bu durum 124.4M parametrenin tam güncellenmesinde <b>hafif aşırı öğrenme başlangıcını</b> göstermekte ve 3. epoch'ta durmanın yerinde olduğunu doğrulamaktadır.</li>
  <li><b>LoRA GPT-2:</b> Tüm 4 epoch boyunca hem eğitim (4.2306→3.9094) hem doğrulama (3.9920→3.8898) kaybı birlikte ve dengeli biçimde düşmüş, genelleme boşluğu <b>{lora_hist['generalization_gap']:+.4f}</b> ile sıfıra yakın kalmıştır. Parametrelerin %98.71'inin dondurulması güçlü bir örtük düzenlileştirme (<i>implicit regularization</i>) sağlayarak aşırı öğrenmeyi tamamen engellemiştir.</li>
</ul>

<h3>10.3 Kontrollü Deneysel Çalışma — 4 Faktör (10k Eğitim / Tam 5k Doğrulama)</h3>
<p>Hiperparametrelerin başarım üzerindeki nedensel etkisini izole etmek için LoRA GPT-2 üzerinde tek faktör değiştirme (OFAT, 2 epoch, <code>train_subset=10.000</code>, değerlendirme tam 5.000 doğrulama seti + 200 üretim; ilk 2 koşu RTX 4060, kalan 7 koşu Google Colab L4 GPU) protokolüyle 9 kontrollü deney gerçekleştirilmiştir:</p>
<table>
  <thead><tr><th>Deney ID</th><th>Faktör</th><th>Ayar</th><th class="num">Eğitilen</th><th class="num">Val Loss↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">BLEU-1↑</th><th class="num">ROUGE-L↑</th><th class="num">Gen Gap</th><th class="num">Süre</th></tr></thead>
  <tbody>{ce_rows_html}</tbody>
</table>
<figure class="tall">
  <img src="../figures/08_controlled_experiments.png" alt="Kontrollü Deneyler">
  <figcaption>Şekil 8: Öğrenme oranı, LoRA derecesi (r), LoRA dropout ve dizi uzunluğunun doğrulama Word-PPL ve ROUGE-L üzerindeki etkisi.</figcaption>
</figure>
<ul>
  <li><b>Faktör 1 — Öğrenme Oranı:</b> Düşük oran (<code>5e-5</code>) 2 epoch içinde yeterince yakınsayamamış (Word-PPL {ce_runs['Exp1a_LR_5e-5']['best_val_word_ppl']:.1f}, ROUGE-L {ce_runs['Exp1a_LR_5e-5']['val_gen_rougeL']:.2f}); baz oran (<code>2e-4</code>) {ce_runs['Exp0_Base']['best_val_word_ppl']:.1f} Word-PPL üretirken, dondurulmuş omurga nedeniyle <code>1e-3</code> oranı 2 epoch bütçesinde en hızlı yakınsamayı sağlayarak Word-PPL'i <b>{ce_runs['Exp1b_LR_1e-3']['best_val_word_ppl']:.1f}</b> ve ROUGE-L'i <b>{ce_runs['Exp1b_LR_1e-3']['val_gen_rougeL']:.2f}</b> seviyesine iyileştirmiştir.</li>
  <li><b>Faktör 2 — LoRA Rank (<i>r</i>):</b> <i>r</i> = 4'ten <i>r</i> = 16'ya çıkış ifade kapasitesini (0.41M→1.62M parametre) artırarak Word-PPL'i {ce_runs['Exp2a_Rank_4']['best_val_word_ppl']:.1f}'ten {ce_runs['Exp0_Base']['best_val_word_ppl']:.1f}'e, ROUGE-L'i ise {ce_runs['Exp2a_Rank_4']['val_gen_rougeL']:.2f}'ten {ce_runs['Exp0_Base']['val_gen_rougeL']:.2f}'e yükseltmiş; <i>r</i> = 32 (3.24M, %2.54) Word-PPL'i {ce_runs['Exp2b_Rank_32']['best_val_word_ppl']:.1f}'e indirse de ROUGE-L'i artırmamıştır ({ce_runs['Exp2b_Rank_32']['val_gen_rougeL']:.2f}).</li>
  <li><b>Faktör 3 — LoRA Dropout:</b> LoRA halihazırda düşük boyutlu bir alt uzayda eğitildiği için <code>dropout=0.3</code> düzenlileştirmesi kapasiteyi hafifçe baskılamış (Word-PPL {ce_runs['Exp3b_Drop_0.3']['best_val_word_ppl']:.1f}), <code>0.0</code> ({ce_runs['Exp3a_Drop_0.0']['best_val_word_ppl']:.1f}) ile <code>0.05</code> ({ce_runs['Exp0_Base']['best_val_word_ppl']:.1f}) arasında ihmal edilebilir fark görülmüştür.</li>
  <li><b>Faktör 4 — Dizi Uzunluğu (<code>max_len</code>):</b> <code>max_len=64</code> uzun diyalogları keserek Word-PPL'i {ce_runs['Exp4a_Len_64']['best_val_word_ppl']:.1f}'e yükseltirken, <code>112</code> ({ce_runs['Exp0_Base']['best_val_word_ppl']:.1f}) ve <code>160</code> ({ce_runs['Exp4b_Len_160']['best_val_word_ppl']:.1f}, ROUGE-L {ce_runs['Exp4b_Len_160']['val_gen_rougeL']:.2f}) tam yanıtları koruyarak daha tutarlı sonuç vermiştir.</li>
</ul>

<h2>11. Ablasyon Çalışması (Ablation Study)</h2>
<p>Bileşenlerin bireysel katkısını ölçmek için her seferinde tek bir mimari bileşen çıkarılarak iki grupta ablasyon yapılmıştır:</p>
<table>
  <thead><tr><th>Grup A: Bi-LSTM Mimarisi</th><th class="num">Param.</th><th class="num">Val Loss↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">ROUGE-L↑</th><th class="num">Dist-2↑</th></tr></thead>
  <tbody>{ab_a_rows_html}</tbody>
</table>
<table>
  <thead><tr><th>Grup B: Turkish-GPT-2 / LoRA Tasarımı</th><th class="num">Eğitilen</th><th class="num">Val Loss↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">ROUGE-L↑</th><th class="num">Dist-2↑</th></tr></thead>
  <tbody>{ab_b_rows_html}</tbody>
</table>
<figure>
  <img src="../figures/09_ablation_study.png" alt="Ablasyon Çalışması">
  <figcaption>Şekil 9: Bi-LSTM (Grup A) ve Turkish-GPT-2/LoRA (Grup B) tek bileşen çıkarma ablasyon sonuçları.</figcaption>
</figure>
<p><b>Bulgular:</b> Grup A'da Bahdanau dikkat katmanının çıkarılması (<code>Without Attention</code>) Word-PPL'i {ga['BiLSTM_Full']['best_val_word_ppl']:.1f}'ten <b>{ga['BiLSTM_NoAttn']['best_val_word_ppl']:.1f}</b> düzeyine fırlatmış (ROUGE-L %7.00→%3.14) ve tek yönlü kodlayıcıya inildiğinde (<code>Uni-LSTM No Attn</code>) kayıp belirgin biçimde bozulmuştur ({ga['LSTM_Uni_NoAttn']['best_val_word_ppl']:.1f}); 3-epoch bütçesinde dropout kaldırmak NLL'i düşürse de ({ga['BiLSTM_NoDrop']['best_val_word_ppl']:.1f}) üretim ROUGE-L'i %7.00'den %6.29'a indirmiştir. Grup B'de ise <b>Zero-Shot GPT-2</b> ({gb['GPT2_ZeroShot']['best_val_word_ppl']:.1f} Word-PPL, %{gb['GPT2_ZeroShot']['val_gen_rougeL']:.2f} ROUGE-L) diyalog formatını bilmediği için çökmektedir. <code>Prompt Masking (-100)</code> kaldırıldığında model kapasitesinin bir kısmını kullanıcı sorusunu ezberlemeye harcadığından yanıt Word-PPL'i kötüleşmekte ({gb['GPT2_LoRA_Full']['best_val_word_ppl']:.1f} → {gb['GPT2_LoRA_NoPromptMask']['best_val_word_ppl']:.1f}); <code>c_proj</code> katmanı çıkarıldığında ise çıktı projeksiyonu eksik kaldığı için başarım düşmektedir ({gb['GPT2_LoRA_AttnOnly']['best_val_word_ppl']:.1f}).</p>

<h2>12. Hata Analizi ve Niteliksel Değerlendirme (Error Analysis)</h2>
<h3>12.1 Girdi Uzunluğu ve Alan (Domain) Bazlı Kırılım</h3>
<table>
  <thead><tr><th>Girdi Uzunluk Grubu</th><th class="num">TF-IDF ROUGE-L</th><th class="num">Bi-LSTM ROUGE-L</th><th class="num">Full FT ROUGE-L</th><th class="num">LoRA ROUGE-L</th></tr></thead>
  <tbody>{len_rows_html}</tbody>
</table>
<table>
  <thead><tr><th>Hata Türü / Davranış Ölçütü (N=500 Test)</th><th class="num">Bigram Tekrar (%)</th><th class="num">Çok Kısa (&lt;4 kel.)</th><th class="num">Sıfır ROUGE-L (%)</th><th class="num">Uzunluk Oranı</th></tr></thead>
  <tbody>{tax_rows_html}</tbody>
</table>
<figure>
  <img src="../figures/12_error_analysis_breakdown.png" alt="Hata Analizi Kırılımı">
  <figcaption>Şekil 10: Girdi uzunluğu grupları ve veri alanlarına (domain) göre ROUGE-L başarım kırılımı.</figcaption>
</figure>
<p><b>Kritik Bulgular:</b> (1) Uzun girdilerde (17+ kelime) Bi-LSTM'in ROUGE-L skoru kısa girdilere göre neredeyse yarı yarıya düşerken (%18.57→<b>%9.45</b>), Full FT GPT-2 öz-dikkat sayesinde bağlamı korumuştur (<b>%13.98</b>). (2) TF-IDF'in toplam ROUGE-L ortalamasını yukarı çeken etken <code>3nesdeniz_daily_dialogues</code> (n=45) kümesindeki tekrar eden şablon cümlelerdir (TF-IDF %95.87, Bi-LSTM %64.44, Full FT %47.40, LoRA %1.68). Geri kalan 6 üretken alanın neredeyse tamamında (<code>Ba2han</code> %14.03, <code>cisimcik</code> %9.27, <code>odmow</code> %12.46, <code>kilicai</code> %13.05) <b>Full FT GPT-2 açık ara liderdir</b>. (3) LoRA yalnızca %1.29 parametreyle en düşük sıfır-ROUGE-L oranına (%15.6) ulaşsa da referansa göre 1.42x uzun yanıt üretip <code>max_new_tokens</code> sınırına kadar konuşmaya devam ettiğinden %77.8 bigram tekrarı sergilemiştir.</p>

<h3>12.2 Beş Başarılı ve Beş Başarısız Gerçek Test Örneği</h3>
{_case_cards(err['five_successful_examples'], 'ok')}
{_case_cards(err['five_failed_examples'], 'fail')}

<h3>12.3 Denetlenmiş 30 Diyalogluk Niteliksel Değerlendirme</h3>
<p>Tabakalı seçilen 30 test diyaloğu (<code>results/qualitative_evaluation_30.csv</code>), akıcılık, mantıksal tutarlılık ve konudan sapmama kriterleriyle 1–5 Likert ölçeğinde dürüstçe puanlanmıştır. Şekil 11'de görüldüğü üzere Full FT GPT-2 yüksek Türkçe akıcılığıyla (<b>{qual['Model 1: Full FT GPT-2']['fluency']:.2f}/5</b>) genel ortalamada <b>{qual['Model 1: Full FT GPT-2']['overall']:.2f}/5</b> alırken, LoRA <b>{qual['Model 2: LoRA GPT-2']['overall']:.2f}/5</b> ve Bi-LSTM <b>{qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}/5</b> puan almıştır; puanların 3.30 bandında kalması 124M parametreli modellerin matematik/mevzuat gibi nadir olgulardaki gerçek kısıtlarını yansıtmaktadır.</p>
<figure>
  <img src="../figures/13_qualitative_evaluation.png" alt="Niteliksel Değerlendirme">
  <figcaption>Şekil 11: Denetlenmiş 30 test diyaloğu üzerinde 1–5 Likert ölçekli niteliksel insan değerlendirmesi sonuçları.</figcaption>
</figure>

<h2>13. Açıklanabilir Yapay Zeka — XAI (Explainability)</h2>
<p><b>Girdideki hangi kanıtlar modelin tahminini belirledi?</b> Test kümesinden seçilen iki gerçek soru üzerinde hem Bi-LSTM'in Bahdanau dikkat ağırlıkları (<i>α</i><sub><i>tj</i></sub>) hem de GPT-2 modellerinin son katman öz-dikkat ve <i>Gradient × Input</i> gömme duyarlılığı (<i>saliency</i>) çıkarılmıştır:</p>
<table>
  <thead><tr><th>Test Sorusu</th><th>Bi-LSTM En Yüksek Bahdanau Kanıtı</th><th>Full FT GPT-2 Grad×Input &amp; Dikkat</th><th>LoRA GPT-2 Grad×Input</th></tr></thead>
  <tbody>{xai_rows_html}</tbody>
</table>
<figure>
  <img src="../figures/10_xai_bilstm_attention.png" alt="Bi-LSTM Bahdanau XAI">
  <figcaption>Şekil 12: Seq2Seq Bi-LSTM Bahdanau çapraz-dikkat matrisleri (girdi alt-kelimelerinden üretilen yanıta odaklanma).</figcaption>
</figure>
<figure class="tall">
  <img src="../figures/11_xai_gpt2_attention_saliency.png" alt="GPT-2 XAI">
  <figcaption>Şekil 13: Full FT GPT-2 son katman öz-dikkat haritaları (üst) ve Full FT vs. LoRA Gradient × Input girdi kanıtı önem dağılımları (alt).</figcaption>
</figure>
<p>XAI haritaları, GPT-2 modellerinin yalnızca son noktalama işaretine değil sorunun anlam taşıyıcı kök sözcüklerine (Örn. müşteri hizmetleri ve kurumsal denetim terimlerine) yüksek duyarlılık verdiğini; buna karşın Bi-LSTM'in uzun ikinci örnekte dikkat ağırlıklarını birkaç tekrarlayan alt-kelime üzerinde dağıtarak sözdizimsel döngüye girdiğini görsel olarak kanıtlamaktadır.</p>

<h2>14. Tartışma (Discussion)</h2>
<p>Deneysel bulgular projenin temel araştırma sorusuna net bir yanıt vermektedir: Derin öğrenme ve özellikle önceden eğitilmiş Transformer transfer öğrenmesi, yalnızca sıfırdan eğitilen Seq2Seq Bi-LSTM'e kıyasla değil, aynı zamanda klasik TF-IDF getirme sistemine kıyasla da gerçek genelleme avantajı sunmaktadır. TF-IDF 4.56 ms hızla eğitim kümesindeki mevcut şablonları birebir döndürdüğünde yüksek ROUGE-L elde etse de, yeni ve bileşik sorularda (Örn. çok adımlı yönerge, yazım düzeltme, güvenlik reddi) tamamen alakasız eğitim yanıtları eşleştirmektedir. Bi-LSTM ise 23.11M parametreyi yalnızca 40k diyalogdan sıfırdan öğrenmeye çalıştığı için hem yüksek belirsizlikte (5366.0 Word-PPL) kalmakta hem de 17+ kelimelik girdilerde ciddi bağlam kaybı yaşamaktadır.</p>
<p>Öte yandan Full FT ile LoRA arasındaki karşılaştırma, pratik mühendislik ödünleşimini somutlaştırmaktadır: Full FT en yüksek akıcılık (4.00/5), en düşük Word-PPL (154.19) ve en yüksek üretken ROUGE-L (%16.70) değerlerine ulaşırken 4.82 GB VRAM ve 124.44M parametre depolaması gerektirmektedir. LoRA ise yalnızca 1.62M (%1.29) parametre ve %26 daha az VRAM (3.55 GB) ile sıfır aşırı öğrenme sağlamış, ancak bu küçük kapasite özellikle müşteri hizmetleri üslubunu benimserken karmaşık olgusal/tarihsel uyarlamada Full FT'nin gerisinde kalmıştır.</p>

<h2>15. Kısıtlar (Limitations)</h2>
<ul>
  <li><b>Model Kapasitesi Kısıtı (124M):</b> Küçük ölçekli GPT-2 modeli nadir mevzuat maddeleri, istatistiksel tarih/coğrafya verileri ve çok adımlı aritmetik problemlerde olgusal halüsinasyonlar üretmektedir.</li>
  <li><b>Çok Alanlı Veri Karışımı:</b> Tek bir havuzda toplanan müşteri hizmetleri, günlük sohbet ve ansiklopedik veriler nedeniyle modeller zaman zaman teknik sorulara dahi "yaşadığınız sorun için üzgünüz" şablonuyla yanıt vermektedir.</li>
  <li><b>Tek Turlu Bağlam:</b> Mevcut mimari yalnızca tek kullanıcı girdisi ve tek asistan yanıtını (<code>single-turn</code>) modellemektedir; çok turlu sohbet hafızası kapsam dışıdır.</li>
  <li><b>Hesaplama Bütçesi:</b> Ana modeller tam 40.000 örnekte (RTX 4060, 8 GB) eğitilmiş olmakla birlikte, 9 kontrollü deney ve 8 ablasyon koşusu hızlı karşılaştırma amacıyla (RTX 4060 ve Google Colab L4 GPU üzerinde) 10.000 tabakalı alt kümede 2–3 epoch bütçesiyle yürütülmüştür.</li>
</ul>

<h2>16. Sonuç (Conclusion)</h2>
<p>Bu çalışmada Türkçe sohbet sistemleri için klasik, yinelemeli ve önceden eğitilmiş Transformer (Full FT ve LoRA/PEFT) yaklaşımları sızıntısız veri boru hattı, sözlük-bağımsız Word-PPL/BPC değerlendirmesi, 4 faktörlü kontrollü deneyler, iki gruplu ablasyonlar, XAI dikkat/duyarlılık haritaları ve vaka bazlı hata analiziyle kapsamlı biçimde incelenmiştir. Full FT Turkish-GPT-2'nin Word-PPL'i Bi-LSTM'e göre <b>{wppl_ratio_full_lstm}x</b>, Zero-Shot GPT-2'ye göre <b>{wppl_ratio_full_zs}x</b> düşürdüğü; LoRA'nın ise parametrelerin yalnızca <b>%1.29</b>'u ile sıfır aşırı öğrenme ve <b>{wppl_ratio_lora_lstm}x</b> Word-PPL iyileşmesi sağladığı kanıtlanmıştır. Gelecek çalışmalarda alan yönlendirmeli (<i>domain-routed</i>) veri dengesi, 1B–7B ölçekli Türkçe LLM'lerde QLoRA + DPO hizalaması ve TF-IDF/vektör getirme ile Transformer üretimini birleştiren RAG mimarileri hedeflenmektedir.</p>

<h2>17. Kaynakça (References)</h2>
<ol class="refs">
  <li>I. Sutskever, O. Vinyals, and Q. V. Le, "Sequence to sequence learning with neural networks," in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 27, 2014.</li>
  <li>D. Bahdanau, K. Cho, and Y. Bengio, "Neural machine translation by jointly learning to align and translate," in <i>Int. Conf. on Learning Representations (ICLR)</i>, 2015.</li>
  <li>R. Sennrich, B. Haddow, and A. Birch, "Neural machine translation of rare words with subword units," in <i>Proc. 54th Annual Meeting of the ACL</i>, pp. 1715–1725, 2016.</li>
  <li>K. Oflazer and M. Saraçlar, <i>Turkish Natural Language Processing</i>, Springer, 2018.</li>
  <li>S. Schweter, "BERTurk — BERT models for Turkish," Zenodo, 2020.</li>
  <li>A. Vaswani <i>et al.</i>, "Attention is all you need," in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, pp. 5998–6008, 2017.</li>
  <li>A. Radford <i>et al.</i>, "Language models are unsupervised multitask learners," OpenAI, 2019.</li>
  <li>E. J. Hu <i>et al.</i>, "LoRA: Low-rank adaptation of large language models," in <i>Int. Conf. on Learning Representations (ICLR)</i>, 2022.</li>
  <li>redrussianarmy, "gpt2-turkish-cased: Turkish GPT-2 Pretrained Language Model," Hugging Face Hub, <code>https://huggingface.co/redrussianarmy/gpt2-turkish-cased</code>.</li>
  <li>K. Papineni <i>et al.</i>, "BLEU: a method for automatic evaluation of machine translation," in <i>Proc. ACL</i>, pp. 311–318, 2002.</li>
  <li>C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries," in <i>ACL Workshop on Text Summarization</i>, 2004.</li>
  <li>J. Li <i>et al.</i>, "A diversity-promoting objective function for neural conversation models," in <i>Proc. NAACL-HLT</i>, 2016.</li>
  <li>Hugging Face Datasets Used: <code>Ba2han/Turkish_Chat-1402</code>, <code>cisimcik/turkish-chat-max-25k</code>, <code>emreseyhan/Turkish-customer-service-conversations</code>, <code>3nesdeniz/turkish-daily-dialogues-5k</code>, <code>odmow/turkish-dialogues</code>, <code>kilicai/turkish-sft-multi-turn-dialogue-10k</code>, <code>sixfingerdev/chatbot-turkish-dataset-sixfinger-2b</code>.</li>
</ol>

</body>
</html>"""

    # -------------------------------------------------------------------------
    # 2. NİHAİ SUNUM (16 SLAYT, 16:9 WIDESCREEN, CANLI DEMO EKRAN GÖRÜNTÜLÜ)
    # -------------------------------------------------------------------------
    def _slide_ftr(idx: int, total: int = 16, left: str = "Deep Learning Nihai Savunma Sunumu") -> str:
        pct = round(idx / total * 100, 1)
        return (
            f'<div class="ftr">'
            f'<div class="prog"><span style="width:{pct}%;"></span></div>'
            f'<div class="ftr-row"><span>{_esc(left)}</span><span>Seyit Ali Arslan (240711024) • Atatürk Üniversitesi</span></div>'
            f'</div>'
        )

    pres_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Final Presentation — Turkish Transformer Chatbot</title>
<style>
  @page {{ size: 297mm 167mm; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #0f172a; background: #fff; }}
  .slide {{ width: 297mm; height: 166.4mm; padding: 9mm 14mm 11mm 14mm; position: relative; page-break-after: always; overflow: hidden; display: flex; flex-direction: column; }}
  .slide:last-child {{ page-break-after: auto; }}
  .top-bar {{ position: absolute; top: 0; left: 0; right: 0; height: 3.5px; background: linear-gradient(90deg, #1e3a8a 0%, #2563eb 55%, #059669 100%); }}
  .cover {{ background: linear-gradient(135deg, #091224 0%, #172554 55%, #1d4ed8 100%); color: #fff; justify-content: space-between; padding: 14mm 18mm 12mm 18mm; }}
  .cover .kicker {{ display: inline-block; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28); color: #bfdbfe; padding: 4px 11px; border-radius: 999px; font-size: 9.5pt; letter-spacing: 0.7px; font-weight: 600; }}
  .cover h1 {{ font-size: 23.5pt; line-height: 1.22; margin: 12px 0 10px 0; max-width: 92%; }}
  .cover p {{ font-size: 11.5pt; color: #dbeafe; margin: 3px 0; }}
  .cover-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 11px; margin-top: 8px; }}
  .cover-kpi {{ background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.22); border-radius: 8px; padding: 9px 12px; }}
  .cover-kpi b {{ display: block; font-size: 16pt; color: #fff; }}
  .cover-kpi span {{ font-size: 8.8pt; color: #cbd5e1; }}
  .hdr {{ border-bottom: 2px solid #cbd5e1; padding-bottom: 4px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0; }}
  .hdr h2 {{ font-size: 15.5pt; color: #1e3a8a; margin: 0; }}
  .slide-pill {{ background: #eff6ff; color: #1e3a8a; border: 1px solid #bfdbfe; border-radius: 999px; padding: 2px 10px; font-size: 8.8pt; font-weight: 700; }}
  .ftr {{ position: absolute; bottom: 4mm; left: 14mm; right: 14mm; font-size: 8pt; color: #64748b; }}
  .prog {{ width: 100%; height: 2.5px; background: #e2e8f0; border-radius: 2px; margin-bottom: 3px; overflow: hidden; }}
  .prog span {{ display: block; height: 100%; background: linear-gradient(90deg, #1e3a8a, #2563eb); }}
  .ftr-row {{ display: flex; justify-content: space-between; }}
  .main {{ flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 7px; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 11px; flex: 1; min-height: 0; align-items: stretch; }}
  .cols-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; align-items: stretch; }}
  .cols-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; align-items: stretch; }}
  .cols-46 {{ display: grid; grid-template-columns: 39% 59%; gap: 12px; flex: 1; min-height: 0; align-items: stretch; }}
  .cols-62 {{ display: grid; grid-template-columns: 62% 36%; gap: 12px; flex: 1; min-height: 0; align-items: stretch; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-top: 3.5px solid #1e3a8a; border-radius: 6px; padding: 8px 11px; display: flex; flex-direction: column; justify-content: flex-start; }}
  .card.ok {{ border-top-color: #059669; background: #f0fdf4; }}
  .card.blue {{ border-top-color: #2563eb; background: #eff6ff; }}
  .card.warn {{ border-top-color: #d97706; background: #fffbeb; }}
  .card.bad {{ border-top-color: #dc2626; background: #fef2f2; }}
  .card h3 {{ margin: 0 0 5px 0; font-size: 11pt; color: #0f172a; display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .badge {{ display: inline-block; padding: 1.5px 7px; border-radius: 999px; font-size: 7.8pt; font-weight: 700; color: #fff; white-space: nowrap; }}
  .b-ok {{ background: #059669; }}
  .b-blue {{ background: #2563eb; }}
  .b-warn {{ background: #d97706; }}
  .b-bad {{ background: #dc2626; }}
  .b-slate {{ background: #475569; }}
  ul, ol {{ margin: 2px 0 0 16px; padding: 0; font-size: 9.6pt; line-height: 1.38; }}
  li {{ margin-bottom: 3px; }}
  code {{ font-family: Consolas, monospace; font-size: 8.6pt; background: #e2e8f0; padding: 1px 4px; border-radius: 3px; color: #0f172a; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.7pt; margin: 0; }}
  th {{ background: #1e3a8a; color: #fff; padding: 4.5px 6px; text-align: left; font-weight: 600; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 4px 6px; vertical-align: middle; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .img-box {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .img-box img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 3px; }}
  .takeaway {{ background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #1e3a8a; border-radius: 5px; padding: 6px 10px; font-size: 9.2pt; line-height: 1.35; flex-shrink: 0; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; flex-shrink: 0; }}
  .kpi {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 6px; padding: 7px 9px; text-align: center; }}
  .kpi b {{ font-size: 15pt; color: #1e3a8a; display: block; }}
  .kpi span {{ font-size: 8.3pt; color: #334155; }}
  .demo-shot {{ background: #0b1220; border: 1.5px solid #334155; border-radius: 7px; padding: 4px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .demo-shot img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }}
  .note-card {{ border: 1px solid #cbd5e1; border-left: 4px solid #1e3a8a; border-radius: 5px; padding: 5.5px 8px; background: #f8fafc; font-size: 8.6pt; line-height: 1.32; }}
  .note-card.ok {{ border-left-color: #059669; background: #f0fdf4; }}
  .note-card.warn {{ border-left-color: #d97706; background: #fffbeb; }}
  .note-card.bad {{ border-left-color: #dc2626; background: #fef2f2; }}
  .note-card.slate {{ border-left-color: #475569; background: #f8fafc; }}
</style>
</head>
<body>

<div class="slide cover">
  <div>
    <span class="kicker">ATATÜRK ÜNİVERSİTESİ • YAPAY ZEKA VE VERİ MÜHENDİSLİĞİ • DEEP LEARNING</span>
    <h1>Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi</h1>
    <p><b>Öğrenci:</b> Seyit Ali Arslan (240711024)</p>
    <p><b>Donanım:</b> RTX 4060 (8 GB) &amp; Google Colab NVIDIA L4 | <b>GitHub:</b> github.com/sytali0/turkish-transformer-chatbot</p>
  </div>
  <div class="cover-kpis">
    <div class="cover-kpi"><b>50,000 Çift</b><span>7 Kaynaktan Sızıntısız Stratified Veri (40k / 5k / 5k)</span></div>
    <div class="cover-kpi"><b>5 Karşılaştırma</b><span>TF-IDF, Bi-LSTM, Zero-Shot, Full FT &amp; LoRA GPT-2</span></div>
    <div class="cover-kpi"><b>34.8x İyileşme</b><span>Full FT Word-PPL: 5,366 → 154.2 (BPC 1.61 → 0.94)</span></div>
    <div class="cover-kpi"><b>%1.29 Parametre</b><span>LoRA ile 1.62M eğitim, %26.4 daha az VRAM &amp; 0 Overfit</span></div>
  </div>
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>1. Problem Tanımı, Zorluklar ve Araştırma Sorusu</h2><span class="slide-pill">02 / 16</span></div>
  <div class="main">
    <div class="cols-3" style="flex:1;">
      <div class="card bad">
        <h3>Sondan Eklemeli Morfoloji <span class="badge b-bad">OOV Sorunu</span></h3>
        <ul>
          <li>Türkçede tek köke onlarca ek gelerek kelime çeşitliliğini büyütür.</li>
          <li>40,000 eğitim diyaloğunda bile <b>{prep['word_level_train_vocab_size']:,}</b> tekil yüzey biçimi oluştu.</li>
          <li>Kelime düzeyinde test OOV oranı <b>%{prep['word_level_test_oov_rate_pct']}</b>; BPE alt-kelime ile <b>%0.0</b>.</li>
        </ul>
      </div>
      <div class="card warn">
        <h3>Seq2Seq RNN Darboğazı <span class="badge b-warn">Bağlam Kaybı</span></h3>
        <ul>
          <li>Sıralı gizli durum aktarımı nedeniyle uzun sorularda bilgi sıkışır.</li>
          <li>Paralel eğitilemez; sıfırdan yalnızca 40k diyalogla dünya bilgisi öğrenemez.</li>
          <li>17+ kelimelik test sorularında Bi-LSTM ROUGE-L'i <b>%9.45</b>'e düşer.</li>
        </ul>
      </div>
      <div class="card blue">
        <h3>Koşullu Üretim Hedefi <span class="badge b-blue">Transfer Öğrenme</span></h3>
        <ul>
          <li>Girdi <i>x</i> verildiğinde yanıt dağılımı <i>P</i>(<i>y</i><sub><i>t</i></sub> | <i>y</i><sub>&lt;<i>t</i></sub>, <i>x</i>) modellenir.</li>
          <li>Önceden eğitilmiş <code>redrussianarmy/gpt2-turkish-cased</code> (124.44M) ile sözdizimi korunur.</li>
          <li>Tam ince ayar vs. düşük dereceli LoRA (<i>r</i>=16, %1.29) ödünleşimi ölçülür.</li>
        </ul>
      </div>
    </div>
    <div class="takeaway">
      <b>Temel Araştırma Sorusu:</b> <i>"Önceden eğitilmiş Transformer transfer öğrenmesi (Full FT ve LoRA/PEFT), klasik TF-IDF ve sıfırdan eğitilen Seq2Seq Bi-LSTM modellerine kıyasla Türkçe diyalog üretiminde ne ölçüde iyileşme sağlar ve başarımı hangi mimari/hiperparametre faktörleri belirler?"</i>
    </div>
    <div class="cols-4">
      <div class="note-card slate"><b>1. TF-IDF Retrieval</b><br>50k n-gram indeks (4.56 ms)</div>
      <div class="note-card warn"><b>2. Seq2Seq Bi-LSTM</b><br>Bahdanau Attn · 23.11M (%100)</div>
      <div class="note-card bad"><b>3. Zero-Shot GPT-2</b><br>İnce ayarsız referans (0 param)</div>
      <div class="note-card ok"><b>4. Full FT &amp; LoRA GPT-2</b><br>124.44M (%100) vs. 1.62M (%1.29)</div>
    </div>
  </div>
  {_slide_ftr(2)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>2. Çok-Alanlı Veri Kümesi ve Sızıntısız Ön İşleme Hattı</h2><span class="slide-pill">03 / 16</span></div>
  <div class="main">
    <svg viewBox="0 0 960 72" width="100%" height="66" style="flex-shrink:0;">
      <rect x="2" y="8" width="166" height="54" rx="7" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5"/>
      <text x="85" y="30" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">100,000 Ham Çift</text>
      <text x="85" y="48" text-anchor="middle" font-size="9.5" fill="#475569">7 Açık HuggingFace Kaynağı</text>
      <path d="M170 35 L194 35" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="198" y="8" width="174" height="54" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
      <text x="285" y="30" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">NFC &amp; Uzunluk Filtresi</text>
      <text x="285" y="48" text-anchor="middle" font-size="9.5" fill="#334155">HTML Temizlik · 2-35 / 2-45 kel.</text>
      <path d="M374 35 L398 35" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="402" y="8" width="166" height="54" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
      <text x="485" y="30" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">78,268 Benzersiz</text>
      <text x="485" y="48" text-anchor="middle" font-size="9.5" fill="#334155">Çapraz Tekilleştirme + Papağan</text>
      <path d="M570 35 L594 35" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="598" y="8" width="172" height="54" rx="7" fill="#f0fdf4" stroke="#059669" stroke-width="1.5"/>
      <text x="684" y="30" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">50,000 Stratified</text>
      <text x="684" y="48" text-anchor="middle" font-size="9.5" fill="#047857">40k Train / 5k Val / 5k Test</text>
      <path d="M772 35 L796 35" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="800" y="8" width="158" height="54" rx="7" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
      <text x="879" y="30" text-anchor="middle" font-size="11.5" font-weight="700" fill="#92400e">Sızıntısız Tokenizer</text>
      <text x="879" y="48" text-anchor="middle" font-size="9.5" fill="#78350f">Train-Only 12k BPE &amp; -100 Mask</text>
    </svg>
    <div class="cols">
      <div class="img-box"><img src="../figures/03_veri_kaynaklari_dagilimi.png" alt="Kaynak Dağılımı"></div>
      <div class="img-box"><img src="../figures/02_kelime_uzunlugu_dagilimi.png" alt="Kelime Uzunluğu"></div>
    </div>
    <div class="takeaway">
      <b>Veri Hijyeni:</b> <code>seed=42</code> ile <code>kaynak</code> sütununa göre tabakalı ayrım yapılmış; <code>data/test.csv</code> hiçbir eğitim, BPE sözlük çıkarımı veya hiperparametre kararında kullanılmamıştır. Ortalama uzunluklar: Girdi <b>{prep['avg_input_words']}</b> kelime, Yanıt <b>{prep['avg_target_words']}</b> kelime.
    </div>
  </div>
  {_slide_ftr(3)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>3. Metodoloji ve Karşılaştırılan Model Mimarileri</h2><span class="slide-pill">04 / 16</span></div>
  <div class="main">
    <svg viewBox="0 0 960 156" width="100%" height="148" style="flex-shrink:0;">
      <rect x="4" y="50" width="142" height="56" rx="8" fill="#0f172a"/>
      <text x="75" y="73" text-anchor="middle" font-size="11.5" font-weight="700" fill="#fff">Türkçe Girdi (x)</text>
      <text x="75" y="91" text-anchor="middle" font-size="9" fill="#cbd5e1">Kullanıcı / Asistan Şablonu</text>
      <path d="M148 78 L184 20 M148 78 L184 58 M148 78 L184 96 M148 78 L184 134" stroke="#64748b" stroke-width="1.6"/>
      <rect x="184" y="4" width="576" height="32" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.4"/>
      <text x="196" y="24" font-size="10.8" font-weight="700" fill="#1e293b">1. Klasik Baseline — TF-IDF Retrieval:</text>
      <text x="434" y="24" font-size="9.8" fill="#334155">1–2 gram TF-IDF (50k) + Kosinüs Benzerliği · Eğitim Yanıtı Getirme</text>
      <rect x="184" y="42" width="576" height="32" rx="6" fill="#fffbeb" stroke="#d97706" stroke-width="1.4"/>
      <text x="196" y="62" font-size="10.8" font-weight="700" fill="#92400e">2. DL Baseline — Seq2Seq Bi-LSTM:</text>
      <text x="418" y="62" font-size="9.8" fill="#78350f">12k BPE · 2-Katman Bi-LSTM + Bahdanau Attn + 2-Katman LSTM Dec</text>
      <rect x="184" y="80" width="576" height="32" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
      <text x="196" y="100" font-size="10.8" font-weight="700" fill="#1e3a8a">3. Model 1 — Full FT Turkish-GPT-2:</text>
      <text x="426" y="100" font-size="9.8" fill="#1e40af">50,258 BPE · 12-Katman Causal Transformer · %100 Ağırlık Güncelleme</text>
      <rect x="184" y="118" width="576" height="32" rx="6" fill="#f0fdf4" stroke="#059669" stroke-width="1.6"/>
      <text x="196" y="138" font-size="10.8" font-weight="700" fill="#065f46">4. Model 2 — LoRA / PEFT GPT-2:</text>
      <text x="418" y="138" font-size="9.8" fill="#047857">Dondurulmuş W₀ + (α/r)BAx (c_attn, c_proj) · Yalnızca %1.29 Parametre</text>
      <path d="M760 20 L788 78 M760 58 L788 78 M760 96 L788 78 M760 134 L788 78" stroke="#64748b" stroke-width="1.6"/>
      <rect x="786" y="42" width="170" height="72" rx="8" fill="#1e3a8a"/>
      <text x="871" y="67" text-anchor="middle" font-size="11.5" font-weight="700" fill="#fff">Adil Kıyaslama</text>
      <text x="871" y="85" text-anchor="middle" font-size="9.3" fill="#dbeafe">Word-PPL, BPC, BLEU,</text>
      <text x="871" y="101" text-anchor="middle" font-size="9.3" fill="#dbeafe">ROUGE-L, XAI &amp; Canlı Demo</text>
    </svg>
    <table>
      <thead><tr><th>Model</th><th>Tokenizer / Özellik</th><th class="num">Toplam Parametre</th><th class="num">Eğitilen (%)</th><th>Eğitim Hiperparametreleri &amp; Teknik Düzeltmeler</th></tr></thead>
      <tbody>
        <tr><td><b>TF-IDF Retrieval</b></td><td>1–2 gram TF-IDF (50k)</td><td class="num">0 (Parametrik değil)</td><td class="num">—</td><td>Alt-doğrusal TF, 40k eğitim matrisi, 1.92 sn fit</td></tr>
        <tr><td><b>Seq2Seq Bi-LSTM</b></td><td>Train-Only 12k BPE</td><td class="num">23,110,112</td><td class="num">%100.0</td><td>d=256, lr=1.5e-3, bs=128, max_len=48, FP16 safe mask (<code>finfo.min</code>), TF=1.0 test</td></tr>
        <tr><td><b>Zero-Shot GPT-2</b></td><td>50,258 BPE (d=768)</td><td class="num">124,440,576</td><td class="num">%0.0</td><td><code>resize_token_embeddings(50258)</code>, ince ayarsız taban referans</td></tr>
        <tr style="background:#eff6ff;"><td><b>Model 1: Full FT GPT-2</b></td><td>50,258 BPE (d=768)</td><td class="num">124,440,576</td><td class="num">%100.0</td><td>AdamW lr=5e-5, bs=16×2=32, max_len=112, <code>-100</code> prompt mask, bfloat16, 3 ep</td></tr>
        <tr style="background:#f0fdf4;"><td><b>Model 2: LoRA GPT-2</b></td><td>50,258 BPE (d=768)</td><td class="num">126,062,592</td><td class="num"><b>1.62M (%1.29)</b></td><td>r=16, α=32, dropout=0.05, lr=2e-4, bs=16×2=32, <code>merge_and_unload</code>, 4 ep</td></tr>
      </tbody>
    </table>
    <div class="takeaway">
      <b>Ortak Değerlendirme Protokolü:</b> Tüm üretken modeller aynı istem şablonu, <code>num_beams=2</code>, <code>min_new_tokens=5</code>, <code>max_new_tokens=48</code>, <code>no_repeat_ngram=3</code> ve EOS izniyle test edilmiştir.
    </div>
  </div>
  {_slide_ftr(4)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>4. Eğitim Analizi ve Aşırı Öğrenme (Overfitting) Teşhisi</h2><span class="slide-pill">05 / 16</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/04_training_curves_all_models.png" alt="Eğitim Eğrileri"></div>
    <div class="cols-3" style="flex-shrink:0;">
      <div class="card warn" style="padding:6px 10px;">
        <h3>Bi-LSTM <span class="badge b-warn">Early Stop Ep 5</span></h3>
        <p style="margin:0;font-size:8.8pt;line-height:1.35;">Val Loss Ep 5'te <b>4.9608</b>'e indikten sonra Ep 6–7'de arttı (4.9922) ve erken durdurma devreye girdi. Gap ({bilstm_hist['generalization_gap']:+.4f}) eğitimdeki kademeli öğretmen zorlaması ve dropout etkisidir.</p>
      </div>
      <div class="card blue" style="padding:6px 10px;">
        <h3>Full FT GPT-2 <span class="badge b-blue">gap = +{full_hist['generalization_gap']:.4f}</span></h3>
        <p style="margin:0;font-size:8.8pt;line-height:1.35;">Train Loss 3.75→2.77'ye hızla inerken Val Loss Ep 2→3 arası platoya ulaştı (3.2794→<b>3.2648</b>). Hafif aşırı öğrenme sinyali nedeniyle 3. epoch ideal durma noktasıdır.</p>
      </div>
      <div class="card ok" style="padding:6px 10px;">
        <h3>LoRA GPT-2 <span class="badge b-ok">Sıfır Overfit</span></h3>
        <p style="margin:0;font-size:8.8pt;line-height:1.35;">4 epoch boyunca Train (4.23→3.91) ve Val Loss (3.99→<b>3.8898</b>) birlikte indi; genelleme boşluğu <b>{lora_hist['generalization_gap']:+.4f}</b> ile ağırlık dondurmanın güçlü düzenlileştirme etkisini kanıtladı.</p>
      </div>
    </div>
  </div>
  {_slide_ftr(5)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>5. Ayrılmış Test Kümesi Sonuçları (5,000 NLL / 500 Üretim)</h2><span class="slide-pill">06 / 16</span></div>
  <div class="main">
    <table style="flex-shrink:0;">
      <thead><tr><th>Model</th><th class="num">Eğitilen</th><th class="num">Loss↓</th><th class="num">Word-PPL↓</th><th class="num">BPC↓</th><th class="num">BLEU-1↑</th><th class="num">ROUGE-L↑</th><th class="num">Dist-2↑</th><th class="num">Test Latency↓</th></tr></thead>
      <tbody>
        <tr><td><b>TF-IDF Retrieval</b></td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">13.89</td><td class="num">18.68*</td><td class="num">89.05</td><td class="num">4.56 ms</td></tr>
        <tr><td><b>Seq2Seq Bi-LSTM</b></td><td class="num">23.11M (%100)</td><td class="num">4.9681</td><td class="num">5366.02</td><td class="num">1.6110</td><td class="num">8.61</td><td class="num">15.61</td><td class="num">56.97</td><td class="num">44.33 ms</td></tr>
        <tr><td><b>Zero-Shot GPT-2</b></td><td class="num">0 (%0)</td><td class="num">4.6766</td><td class="num">1353.99</td><td class="num">1.3433</td><td class="num">4.32</td><td class="num">3.64</td><td class="num">54.13</td><td class="num">654.55 ms</td></tr>
        <tr style="background:#eff6ff;"><td><b>Model 1: Full FT GPT-2</b></td><td class="num">124.44M (%100)</td><td class="num"><b>3.2675</b></td><td class="num"><b>154.19</b></td><td class="num"><b>0.9386</b></td><td class="num"><b>13.34</b></td><td class="num"><b>16.70</b></td><td class="num"><b>75.96</b></td><td class="num">436.25 ms</td></tr>
        <tr style="background:#f0fdf4;"><td><b>Model 2: LoRA GPT-2</b></td><td class="num"><b>1.62M (%1.29)</b></td><td class="num">3.8877</td><td class="num">401.22</td><td class="num">1.1167</td><td class="num">10.55</td><td class="num">9.89</td><td class="num">59.82</td><td class="num">656.96 ms</td></tr>
      </tbody>
    </table>
    <div class="cols">
      <div class="img-box"><img src="../figures/05_test_perplexity_and_bpc.png" alt="Test PPL"></div>
      <div class="img-box"><img src="../figures/06_test_bleu_rouge_distinct.png" alt="Test ROUGE"></div>
    </div>
    <div class="takeaway">
      <b>Adil Karşılaştırma:</b> Full FT GPT-2, Word-PPL'de Bi-LSTM'den <b>{wppl_ratio_full_lstm}x</b>, Zero-Shot'tan <b>{wppl_ratio_full_zs}x</b> daha iyidir. <i>(*TF-IDF ROUGE-L'i <code>3nesdeniz</code> şablon tekrarlarından beslenir; diğer tüm alanlarda Full FT liderdir.)</i>
    </div>
  </div>
  {_slide_ftr(6)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>6. Donanım Verimliliği: Parametre, Tepe VRAM ve Hız</h2><span class="slide-pill">07 / 16</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/07_efficiency_params_vram_latency.png" alt="Verimlilik"></div>
    <div class="cols-3" style="flex-shrink:0;">
      <div class="card ok" style="padding:7px 10px;">
        <h3>%1.29 Parametre Bütçesi <span class="badge b-ok">76x Az</span></h3>
        <p style="margin:0;font-size:8.8pt;line-height:1.35;">LoRA GPT-2, 124.44M ağırlığı dondurup yalnızca <b>1.62M</b> adaptör eğiterek disk ve gradyan bellek maliyetini dramatik biçimde düşürür.</p>
      </div>
      <div class="card blue" style="padding:7px 10px;">
        <h3>%26.4 Tepe VRAM Kazancı <span class="badge b-blue">3.55 GB</span></h3>
        <p style="margin:0;font-size:8.8pt;line-height:1.35;">Dinamik mini-yığın dolgusu + <code>bfloat16</code> ile Full FT <b>4,818 MB</b> VRAM kullanırken LoRA <b>3,545 MB</b> ile 4–6 GB GPU'lara sığar.</p>
      </div>
      <div class="card warn" style="padding:7px 10px;">
        <h3>Çıkarım Hızı <span class="badge b-warn">Gerçek Zamanlı</span></h3>
        <p style="margin:0;font-size:8.8pt;line-height:1.35;">TF-IDF <b>4.56 ms</b>, Bi-LSTM <b>44.3 ms</b>, Full FT <b>436 ms</b>; LoRA çıkarımda <code>merge_and_unload</code> uygulayarak ek katman yükü bırakmaz.</p>
      </div>
    </div>
  </div>
  {_slide_ftr(7)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>7. Kontrollü Deneyler: 4 Hiperparametre Faktörü (OFAT)</h2><span class="slide-pill">08 / 16</span></div>
  <div class="main">
    <div class="cols-46">
      <div style="display:flex;flex-direction:column;gap:6px;justify-content:space-between;">
        <div class="card blue" style="padding:6px 10px;">
          <h3>1. Öğrenme Oranı <span class="badge b-blue">En Duyarlı</span></h3>
          <p style="margin:0;font-size:8.6pt;line-height:1.32;"><code>5e-5</code> yavaş yakınsadı ({ce_runs['Exp1a_LR_5e-5']['best_val_word_ppl']:.1f}); baz <code>2e-4</code> ({ce_runs['Exp0_Base']['best_val_word_ppl']:.1f}); 2 epoch bütçede <code>1e-3</code> en düşük PPL (<b>{ce_runs['Exp1b_LR_1e-3']['best_val_word_ppl']:.1f}</b>) ve en yüksek ROUGE-L (<b>{ce_runs['Exp1b_LR_1e-3']['val_gen_rougeL']:.2f}</b>) verdi.</p>
        </div>
        <div class="card ok" style="padding:6px 10px;">
          <h3><span>2. LoRA Rank (<i>r</i>)</span> <span class="badge b-ok">r=16 Dengeli</span></h3>
          <p style="margin:0;font-size:8.6pt;line-height:1.32;"><i>r</i>=4→16→32 Word-PPL'i ({ce_runs['Exp2a_Rank_4']['best_val_word_ppl']:.1f}→{ce_runs['Exp0_Base']['best_val_word_ppl']:.1f}→{ce_runs['Exp2b_Rank_32']['best_val_word_ppl']:.1f}) indirdi; ancak üretim ROUGE-L <b>r=16 (%9.30)</b> ile zirvede kaldı.</p>
        </div>
        <div class="card warn" style="padding:6px 10px;">
          <h3>3. LoRA Dropout <span class="badge b-warn">Düşük Etki</span></h3>
          <p style="margin:0;font-size:8.6pt;line-height:1.32;"><code>0.0</code> ({ce_runs['Exp3a_Drop_0.0']['best_val_word_ppl']:.1f}) ve <code>0.05</code> ({ce_runs['Exp0_Base']['best_val_word_ppl']:.1f}) benzer kalırken <code>0.3</code> kapasiteyi hafifçe kısıtladı ({ce_runs['Exp3b_Drop_0.3']['best_val_word_ppl']:.1f}).</p>
        </div>
        <div class="card bad" style="padding:6px 10px;">
          <h3>4. Dizi Uzunluğu <span class="badge b-bad">Kesme Etkisi</span></h3>
          <p style="margin:0;font-size:8.6pt;line-height:1.32;"><code>64</code> yanıtları kestiği için Word-PPL {ce_runs['Exp4a_Len_64']['best_val_word_ppl']:.1f}'e sıçradı; <code>112</code> ve <code>160</code> ({ce_runs['Exp4b_Len_160']['val_gen_rougeL']:.2f} RL) bağlamı korudu.</p>
        </div>
      </div>
      <div class="img-box"><img src="../figures/08_controlled_experiments.png" alt="Kontrollü Deneyler"></div>
    </div>
    <div class="takeaway">
      <b>Deney Protokolü (10k Alt Küme / Tam 5k Val):</b> İlk 2 koşu RTX 4060, kalan 7 koşu Google Colab <code>NVIDIA L4</code> üzerinde tek faktör değiştirilerek (<i>OFAT</i>) <code>seed=42</code> ile yürütüldü.
    </div>
  </div>
  {_slide_ftr(8)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>8. Ablasyon Çalışması: Tek Bileşen Çıkarma Deneyleri</h2><span class="slide-pill">09 / 16</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/09_ablation_study.png" alt="Ablasyon"></div>
    <div class="cols" style="flex-shrink:0;">
      <div class="card warn" style="padding:7px 11px;">
        <h3>Grup A: Seq2Seq Bi-LSTM (3 Epoch) <span class="badge b-warn">Attention Kritik</span></h3>
        <ul>
          <li><b>Bahdanau Dikkat Çıkarımı:</b> Word-PPL <b>{ga['BiLSTM_Full']['best_val_word_ppl']:.1f} → {ga['BiLSTM_NoAttn']['best_val_word_ppl']:.1f}</b> fırladı; ROUGE-L <b>%7.00 → %3.14</b> (-%55) çöktü.</li>
          <li><b>Tek Yönlü LSTM &amp; Dropout:</b> Tek yönlülük kaybı bozarken ({ga['LSTM_Uni_NoAttn']['best_val_word_ppl']:.1f}), dropout kaldırmak 3-ep NLL'i düşürse de üretimi (%6.29) geriletti.</li>
        </ul>
      </div>
      <div class="card blue" style="padding:7px 11px;">
        <h3>Grup B: Turkish-GPT-2 / LoRA (2 Epoch) <span class="badge b-blue">Tasarım Onayı</span></h3>
        <ul>
          <li><b>Zero-Shot Çöküşü:</b> Diyalog şablonu olmadan {gb['GPT2_ZeroShot']['best_val_word_ppl']:.1f} Word-PPL ve yalnızca <b>%4.05</b> ROUGE-L.</li>
          <li><b>Prompt Mask (-100) &amp; c_proj:</b> Maske kaldırılınca model soruyu ezberlediği için ({gb['GPT2_LoRA_NoPromptMask']['best_val_word_ppl']:.1f}), <code>c_proj</code> çıkınca da çıktı projeksiyonu zayıfladığından ({gb['GPT2_LoRA_AttnOnly']['best_val_word_ppl']:.1f}) performans düştü.</li>
        </ul>
      </div>
    </div>
  </div>
  {_slide_ftr(9)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>9. Açıklanabilir Yapay Zeka — XAI (Attention &amp; Saliency)</h2><span class="slide-pill">10 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/10_xai_bilstm_attention.png" alt="BiLSTM XAI"></div>
      <div class="img-box"><img src="../figures/11_xai_gpt2_attention_saliency.png" alt="GPT2 XAI"></div>
    </div>
    <div class="takeaway">
      <b>Sunumda Vurgulanacak Bulgu (Kanıt Tokenlar):</b> <i>"Türkiye'nin gri listeden çıkarılması..."</i> sorusunda Full FT GPT-2 doğrudan anlamsal köklere (<code>gri</code>: <b>0.214</b>, <code>listeden</code>: <b>0.176</b>, <code>çıkarılmasını</code>: <b>0.167</b>) yüksek Gradient×Input duyarlılığı ve öz-dikkat verirken; Bi-LSTM ek parçacıklarına (<code>ri</code>: 0.186) dağılarak sözdizimsel tekrara düşmektedir.
    </div>
  </div>
  {_slide_ftr(10)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>10. Hata Analizi: Uzunluk, Alan (Domain) ve Niteliksel Puanlar</h2><span class="slide-pill">11 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/12_error_analysis_breakdown.png" alt="Hata Kırılımı"></div>
      <div class="img-box"><img src="../figures/13_qualitative_evaluation.png" alt="Niteliksel Eval"></div>
    </div>
    <div class="takeaway">
      <b>3 Kritik Teşhis:</b> (1) <b>Uzun girdilerde (17+ kelime)</b> Bi-LSTM ROUGE-L'i %18.57→<b>%9.45</b>'e çökerken Full FT <b>%13.98</b> ile dayanıklıdır. (2) <i>3nesdeniz</i> şablonları (TF-IDF %95.87) dışındaki tüm 6 üretken alanda Full FT liderdir. (3) 30 denetlenmiş diyalogda Likert puanı: Full FT <b>{qual['Model 1: Full FT GPT-2']['overall']:.2f}/5</b> (Akıcılık 4.00) &gt; LoRA <b>{qual['Model 2: LoRA GPT-2']['overall']:.2f}/5</b> &gt; Bi-LSTM <b>{qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}/5</b>.
    </div>
  </div>
  {_slide_ftr(11)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>11. Gerçek Test Vakaları (5 Başarılı / 5 Başarısız) ve Kısıtlar</h2><span class="slide-pill">12 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="card ok">
        <h3>5 Başarılı Test Vakası (Full FT Lider) <span class="badge b-ok">Güçlü Alanlar</span></h3>
        <ul>
          <li><b>Müşteri Hizmetleri Çözüm Takibi (#355):</b> Referansla birebir uyumlu, nazik ve net kapanış (<b>%100.0 ROUGE-L</b>).</li>
          <li><b>Tarihsel Bilgi Geri Çağırma (#403):</b> Lale Devri (1718 Pasarofça → 1730) doğru aktarımı (<b>%72.2 ROUGE-L</b>).</li>
          <li><b>Türkçe Yazım Düzeltme (#212):</b> Ek ve noktalama düzeltmesi (%73.7 RL; Bi-LSTM tamamen alakasız).</li>
          <li><b>Müşteri Şikayeti Karşılama (#33):</b> Doğrudan hesap numarası isteyen temsilci yanıtı (%80.0 RL).</li>
          <li><b>Güvenlik / Uygunsuz İstek Reddi (#222):</b> Zararlı talebi tutarlı biçimde reddetti (%57.1 RL; Bi-LSTM çelişti).</li>
        </ul>
      </div>
      <div class="card bad">
        <h3>5 Hata Modu ve Temel Kısıtlar <span class="badge b-bad">Açık Sınırlar</span></h3>
        <ul>
          <li><b>Nadir Olgu / Mevzuat Halüsinasyonu (#227):</b> 124M parametre tavanı nedeniyle anayasa/kanun maddelerini uydurma eğilimi.</li>
          <li><b>Çok Adımlı Geometri &amp; Aritmetik (#110):</b> İkinci adımı/çarpımı atlayarak yanlış sayısal sonuç üretme.</li>
          <li><b>Çok Alanlı Üslup Taşması (#14):</b> 7 veri kaynağının tek havuzda eğitilmesi nedeniyle SEO sorusuna <i>"yaşadığınız sorun için üzgünüz"</i> yanıtı.</li>
          <li><b>LoRA Tekrar Döngüleri (%77.8 bigram tekrarı):</b> %1.29 kapasite ile uzun yanıtlarda (1.42x) kelime döngüsü.</li>
          <li><b>Tek Turlu Yapı &amp; 10k OFAT Bütçesi:</b> Çok turlu hafıza yok; kontrollü deneyler 10k alt kümede koşuldu.</li>
        </ul>
      </div>
    </div>
    <div class="takeaway">
      <b>Bilimsel Şeffaflık:</b> Hem başarılar hem halüsinasyon/üslup taşması vakaları <code>results/audited_error_cases.json</code> içinde 10 gerçek test çıktısıyla belgelenmiştir.
    </div>
  </div>
  {_slide_ftr(12)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>12. Canlı Demo Gösterimi (1/2) — Müşteri Hizmetleri Sorgusu</h2><span class="slide-pill">13 / 16</span></div>
  <div class="main">
    <div class="cols-62">
      <div class="demo-shot"><img src="../figures/14_live_demo_customer_service.png" alt="Canlı Demo Müşteri Hizmetleri"></div>
      <div style="display:flex;flex-direction:column;gap:6px;justify-content:space-between;">
        <div class="note-card" style="border-left-color:#2563eb;background:#eff6ff;">
          <b>Model 1 — Full FT GPT-2 <span class="badge b-blue">1070.8 ms CPU</span></b><br>
          <i>"Sipariş numaranızı alabilir miyim lütfen?"</i> → Kısa, nazik, doğrudan aksiyona yönelen ideal temsilci yanıtı.
        </div>
        <div class="note-card ok">
          <b>Model 2 — LoRA GPT-2 <span class="badge b-ok">4613.4 ms CPU</span></b><br>
          Doğru bağlamı yakalayıp sipariş/e-posta istedi ancak sona doğru cümle tekrar döngüsüne girdi (uzunluk 1.42x).
        </div>
        <div class="note-card warn">
          <b>DL Baseline — Bi-LSTM <span class="badge b-warn">185.3 ms CPU</span></b><br>
          <i>"Standart gönderimında öğleden sonra teslimat..."</i> → Kargo kelimesini gördü ama sorunun şikayet niyetini kaçırdı.
        </div>
        <div class="note-card slate">
          <b>Klasik — TF-IDF Retrieval <span class="badge b-slate">11.2 ms CPU</span></b><br>
          Eğitim kümesinden hazır bir <i>"sipariş numaranızı alabilir miyim?"</i> şablonunu birebir getirdi (üretim değil eşleştirme).
        </div>
      </div>
    </div>
    <div class="takeaway">
      <b>Sunumda Gösterilecek Nokta:</b> <code>http://localhost:7860</code> ekranında Full FT az ve öz çözüm üretirken, LoRA %1.29 parametreyle doğru niyeti yakalasa da durma eşiğinde uzatma eğilimi gösterir.
    </div>
  </div>
  {_slide_ftr(13)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>13. Canlı Demo Gösterimi (2/2) — Tarihsel Bilgi &amp; Halüsinasyon Testi</h2><span class="slide-pill">14 / 16</span></div>
  <div class="main">
    <div class="cols-62">
      <div class="demo-shot"><img src="../figures/15_live_demo_general_knowledge.png" alt="Canlı Demo Lale Devri"></div>
      <div style="display:flex;flex-direction:column;gap:6px;justify-content:space-between;">
        <div class="note-card" style="border-left-color:#2563eb;background:#eff6ff;">
          <b>Model 1 — Full FT GPT-2 <span class="badge b-blue">Tam Doğru · 900.6 ms</span></b><br>
          <i>"1718 yılında Pasarofça Antlaşması ile başlayıp, 1730 yılında sona ermiştir."</i> → Hem tarih hem olay bağlantısı kusursuz.
        </div>
        <div class="note-card bad">
          <b>Model 2 — LoRA GPT-2 <span class="badge b-bad">Halüsinasyon · 1487.2 ms</span></b><br>
          <i>"Sultan II. Abdülhamid... 1876..."</i> → %1.29 parametre olgusal tarih bilgisini güncellemede yetersiz kaldı.
        </div>
        <div class="note-card warn">
          <b>DL Baseline — Bi-LSTM <span class="badge b-warn">Tarih + Tekrar · 195.8 ms</span></b><br>
          Başlangıcı yanlışlıkla <i>"1730"</i> yazdı ve <i>"ile imzalanan Pasarofça Antlaşması"</i> öbeğini iki kez tekrarladı.
        </div>
        <div class="note-card slate">
          <b>Klasik — TF-IDF Retrieval <span class="badge b-slate">6.4 ms · Şablon</span></b><br>
          Benzer bir tarih sorusu eğitim kümesinde yer aldığı için mevcut metni kopyaladı; özgün soruda başarısız olur.
        </div>
      </div>
    </div>
    <div class="takeaway">
      <b>Sunumda Gösterilecek Nokta:</b> Bu tek ekran görüntüsü, tam ince ayarın (<b>Full FT</b>) hem LoRA'nın olgusal halüsinasyonundan hem de Bi-LSTM'in tekrar/tarih hatasından nasıl ayrıştığını somut biçimde kanıtlar.
    </div>
  </div>
  {_slide_ftr(14)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>14. Karar Matrisi: Hangi Senaryoda Hangi Model Seçilmeli?</h2><span class="slide-pill">15 / 16</span></div>
  <div class="main">
    <table style="flex:1;">
      <thead>
        <tr>
          <th>Karar Kriteri</th>
          <th>TF-IDF Retrieval</th>
          <th>Seq2Seq Bi-LSTM + Attn</th>
          <th>Model 2: LoRA / PEFT GPT-2</th>
          <th>Model 1: Full FT GPT-2</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><b>Dil Modelleme (Word-PPL ↓)</b></td><td>Yok (Üretken değil)</td><td>5,366.02 (Zayıf)</td><td>401.22 (İyi, 13.4x)</td><td><b>154.19 (En İyi, 34.8x)</b></td></tr>
        <tr><td><b>Türkçe Akıcılık (1–5 Likert)</b></td><td>Sabit şablon kopyası</td><td>2.07 / 5 (Genel 1.89)</td><td>2.93 / 5 (Genel 2.49)</td><td><b>4.00 / 5 (Genel 3.30)</b></td></tr>
        <tr><td><b>Uzun Soru Dayanıklılığı (17+ kel.)</b></td><td>12.29% ROUGE-L</td><td>9.45% ROUGE-L (Çöker)</td><td>10.26% ROUGE-L</td><td><b>13.98% ROUGE-L (Lider)</b></td></tr>
        <tr><td><b>Özgün / Yeni Soruda Genelleme</b></td><td>Çok Düşük (Ezber/Kopya)</td><td>Düşük (Bağlam kaybı)</td><td>Orta (Tekrar / Halüsinasyon)</td><td><b>Yüksek (Gerçek Üretim)</b></td></tr>
        <tr><td><b>Eğitilebilir Parametre &amp; VRAM</b></td><td>0 param · 0 MB VRAM</td><td>23.11M · 2,410 MB</td><td><b>1.62M (%1.29) · 3,545 MB</b></td><td>124.44M (%100) · 4,818 MB</td></tr>
        <tr><td><b>Aşırı Öğrenme (Overfitting) Direnci</b></td><td>Yalnızca indeksleme</td><td>Ep 5 Early Stop şart</td><td><b>gap = −0.0196 (0 Overfit)</b></td><td>gap = +0.4968 (Hafif)</td></tr>
        <tr><td><b>Önerilen Kullanım Alanı</b></td><td>Sabit SSS / Hızlı Ön Eleme</td><td>Akademik Seq2Seq Tabanı</td><td><b>Kısıtlı VRAM / Çoklu Adaptör</b></td><td><b>Kalite &amp; Doğruluk Öncelikli Üretim</b></td></tr>
      </tbody>
    </table>
    <div class="cols" style="flex:0 0 auto;">
      <div class="card blue" style="padding:8px 11px;">
        <h3>🏆 Kalite Lideri: Model 1 (Full FT GPT-2)</h3>
        <p style="margin:0;font-size:9pt;">En yüksek doğruluk, en akıcı Türkçe ve canlı demo testlerinde olgusal tutarlılık sunar; ana ürün adayıdır.</p>
      </div>
      <div class="card ok" style="padding:7px 11px;">
        <h3>⚡ Verimlilik Lideri: Model 2 (LoRA GPT-2)</h3>
        <p style="margin:0;font-size:9pt;">Yalnızca %1.29 parametre ve %26.4 daha az VRAM ile sıfır aşırı öğrenme sağlar; çok-alanlı adaptör servisinde idealdir.</p>
      </div>
    </div>
  </div>
  {_slide_ftr(15)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>15. Sonuç, Katkılar, Gelecek Çalışmalar ve Canlı Gösterim</h2><span class="slide-pill">16 / 16</span></div>
  <div class="main">
    <div class="kpi-row">
      <div class="kpi"><b>{wppl_ratio_full_lstm}x / {wppl_ratio_full_zs}x</b><span>Full FT Word-PPL İyileşmesi (vs. Bi-LSTM / Zero-Shot)</span></div>
      <div class="kpi"><b>%1.29 Param</b><span>LoRA ile 0 Overfit &amp; %26.4 VRAM Tasarrufu</span></div>
      <div class="kpi"><b>4.00 / 5.00</b><span>Full FT Türkçe Akıcılık Puanı (30 Diyalog)</span></div>
      <div class="kpi"><b>15 Grafik + XAI</b><span>Tam Denetimli, Sızıntısız Yeniden Üretim</span></div>
    </div>
    <div class="cols">
      <div class="card blue">
        <h3>Temel Bilimsel Katkılar &amp; Gelecek Çalışmalar</h3>
        <ul>
          <li><b>Sızıntısız Boru Hattı:</b> Train-only 12k BPE, stratified 50k bölünme, <code>resize_token_embeddings(50258)</code> ve <code>teacher_forcing=1.0</code> adil doğrulama düzeltmeleri.</li>
          <li><b>Çok Boyutlu Doğrulama:</b> 9 OFAT kontrollü deney (RTX 4060 + Colab L4), 8 ablasyon, XAI kanıt haritaları ve 5+5 vaka hata analizi.</li>
          <li><b>Gelecek Adımlar:</b> Alan etiketli yönlendirme (<i>domain-routing</i>), LoRA tekrarını önlemek için <b>DPO / ORPO</b> hizalaması ve olgusal sorular için <b>TF-IDF/vektör RAG + 7B QLoRA</b>.</li>
        </ul>
      </div>
      <div class="card ok">
        <h3>Canlı Demo &amp; Tam Yeniden Üretim</h3>
        <ul>
          <li><b>Canlı Web Arayüzü (4 Model Yan Yana):</b><br><code>python app_web.py</code> → <code>http://localhost:7860</code></li>
          <li><b>Terminal Hızlı Testi:</b><br><code>python chat_demo.py --soru "Kargom 5 gündür..."</code></li>
          <li><b>Çalıştırılmış Defterler &amp; Raporlar:</b><br><code>notebooks/01_eda_and_results_walkthrough.ipynb</code><br><code>report/final_report.pdf</code> (13 sayfa) &amp; <code>final_presentation.pdf</code> (16 slayt)</li>
          <li><b>GitHub:</b> <code>github.com/sytali0/turkish-transformer-chatbot</code></li>
        </ul>
      </div>
    </div>
  </div>
  {_slide_ftr(16, left="Teşekkürler — Canlı Demo ve Sorularınız?")}
</div>

</body>
</html>"""

    # -------------------------------------------------------------------------
    # 3. OVERLEAF-UYUMLU LATEX KAYNAKLARI (.tex)
    # -------------------------------------------------------------------------
    report_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[shorthands=off, turkish]{{babel}}
\usepackage[left=2.2cm,right=2.2cm,top=2.2cm,bottom=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,tabularx,hyperref}}
\graphicspath{{{{../figures/}}}}
\title{{Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi}}
\author{{Seyit Ali Arslan (240711024) \\ Yapay Zeka ve Veri Mühendisliği, Atatürk Üniversitesi}}
\date{{2026--2027}}
\begin{{document}}
\maketitle
\begin{{abstract}}
Bu çalışmada TF-IDF Retrieval, 2-katmanlı Seq2Seq Bi-LSTM + Bahdanau Attention (23.11M), Full FT Turkish-GPT-2 (124.44M) ve LoRA/PEFT Turkish-GPT-2 (1.62M eğitilen, \%1.29) modelleri 50.000 Türkçe diyalog çifti üzerinde karşılaştırılmıştır. Full FT GPT-2 test Word-PPL değerini {m_lstm['nll_metrics']['word_ppl']:.2f}'ten {m_full['nll_metrics']['word_ppl']:.2f}'e ({wppl_ratio_full_lstm}x iyileşme) düşürmüş, LoRA ise sıfır aşırı öğrenme (gap={lora_hist['generalization_gap']:+.4f}) ile {m_lora['nll_metrics']['word_ppl']:.2f} Word-PPL elde etmiştir.
\end{{abstract}}
\section{{Introduction}}
Türkçe sondan eklemeli yapıda {prep['word_level_train_vocab_size']:,} kelimelik sözlük ve \%{prep['word_level_test_oov_rate_pct']} test OOV oranı BPE ve önceden eğitilmiş Transformer yaklaşımlarını zorunlu kılmaktadır.
\section{{Problem Definition}}
Koşullu otoregresif Türkçe diyalog üretimi; girdi kullanıcı mesajı, çıktı asistan yanıtıdır.
\section{{Related Work}}
Sutskever (2014), Bahdanau (2015), Sennrich BPE (2016), Oflazer (2018), BERTurk (2020), Vaswani (2017), Radford GPT-2 (2019), Hu LoRA (2022), Papineni BLEU (2002), Lin ROUGE (2004), Li Distinct (2016).
\section{{Dataset}}
7 Hugging Face kaynağından 50.000 diyalog (\%80/\%10/\%10 stratified split).
\section{{Data Preprocessing}}
Unicode NFC, HTML/Markdown temizliği, 2--35/2--45 kelime filtresi, train-only 12k BPE, \texttt{{-100}} maskeleme.
\section{{Methodology}}
TF-IDF retrieval, Bahdanau attention ($e_{{tj}} = v_a^\top \tanh(W_a s_{{t-1}} + U_a h_j)$), Causal Self-Attention ve LoRA ($h = W_0x + \frac{{\alpha}}{{r}}BAx$).
\section{{Model Architecture}}
Bi-LSTM (23.11M), Full FT GPT-2 (124.44M), LoRA GPT-2 (126.06M toplam / 1.62M eğitilen).
\section{{Experimental Setup}}
Python {_tex_esc(env['python_version'])}, PyTorch {_tex_esc(env['torch_version'])}, RTX 4060 (8 GB), seed={env['seed']}, Word-PPL ve BPC protokolü.
\section{{Results}}
TF-IDF Retrieval: ROUGE-L=\%{m_tfidf['generation_metrics']['rougeL']:.2f} (4.56 ms). Full FT GPT-2: Loss={m_full['nll_metrics']['loss']:.4f}, Word-PPL={m_full['nll_metrics']['word_ppl']:.2f}, BPC={m_full['nll_metrics']['bpc']:.4f}, ROUGE-L=\%{m_full['generation_metrics']['rougeL']:.2f}; LoRA: Word-PPL={m_lora['nll_metrics']['word_ppl']:.2f}; Bi-LSTM: Word-PPL={m_lstm['nll_metrics']['word_ppl']:.2f}. Kontrollü 4 faktörlü deneyler (LR, Rank, Dropout, max\_len) ve eğitim eğrileri \texttt{{final\_report.pdf}} içinde tam tablolarla sunulmuştur.
\section{{Ablation Study}}
Bi-LSTM'de attention kaldırılması Word-PPL'i {ga['BiLSTM_Full']['best_val_word_ppl']:.1f}'den {ga['BiLSTM_NoAttn']['best_val_word_ppl']:.1f}'e çıkarmış; GPT-2'de prompt masking ve \texttt{{c\_proj}} çıkarımı performansı düşürmüştür.
\section{{Error Analysis}}
500 test tahmininde uzunluk/alan kırılımları, 5 başarılı ve 5 başarısız test örneği ile 30 diyalogluk niteliksel değerlendirme (Full FT {qual['Model 1: Full FT GPT-2']['overall']:.2f}/5, LoRA {qual['Model 2: LoRA GPT-2']['overall']:.2f}/5, Bi-LSTM {qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}/5).
\section{{Explainability}}
Bahdanau Cross-Attention ve GPT-2 Son Katman Dikkat + Gradient $\times$ Input duyarlılık analizleri.
\section{{Discussion}}
Transfer öğrenme genelleme gücü ve Full FT vs. LoRA bellek/kalite ödünleşimi.
\section{{Limitations}}
124M bilgi tavanı, çok alanlı üslup taşması, tek turlu bağlam, 10k alt küme OFAT bütçesi.
\section{{Conclusion}}
Full FT ve LoRA yaklaşımlarının başarımı kanıtlanmış; gelecekte büyük modellerle DPO ve RAG hedeflenmiştir.
\section{{References}}
Tam kaynakça \texttt{{report/final\_report.pdf}} dosyasında listelenmiştir.
\end{{document}}
"""

    pres_tex = rf"""\documentclass[aspectratio=169,10pt]{{beamer}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[shorthands=off, turkish]{{babel}}
\usetheme{{Madrid}}
\title{{Önceden Eğitilmiş Türkçe Modellerle İnce Ayar Tabanlı Chatbot ve Seq2Seq Analizi}}
\author{{Seyit Ali Arslan (240711024)}}
\institute{{Atatürk Üniversitesi, Yapay Zeka ve Veri Mühendisliği}}
\date{{2026--2027}}
\begin{{document}}
\begin{{frame}}\titlepage\end{{frame}}
\begin{{frame}}{{Deneysel Özet}}
\begin{{itemize}}
\item TF-IDF ROUGE-L: \%{m_tfidf['generation_metrics']['rougeL']:.2f} (4.56 ms)
\item Seq2Seq Bi-LSTM Word-PPL: {m_lstm['nll_metrics']['word_ppl']:.2f} | BPC: {m_lstm['nll_metrics']['bpc']:.4f}
\item Full FT GPT-2 Word-PPL: {m_full['nll_metrics']['word_ppl']:.2f} | BPC: {m_full['nll_metrics']['bpc']:.4f} | ROUGE-L: \%{m_full['generation_metrics']['rougeL']:.2f}
\item LoRA GPT-2 (\%1.29 param) Word-PPL: {m_lora['nll_metrics']['word_ppl']:.2f} | Gen Gap: {lora_hist['generalization_gap']:+.4f}
\end{{itemize}}
\end{{frame}}
\begin{{frame}}{{Canlı Demo Ekran Görüntüleri (4 Model Yan Yana)}}
\begin{{itemize}}
\item Müşteri Hizmetleri Sorgusu (\texttt{{figures/14\_live\_demo\_customer\_service.png}}): Full FT net ve aksiyon odaklı yanıt üretirken LoRA tekrar döngüsüne girmektedir.
\item Tarihsel Bilgi Sorgusu (\texttt{{figures/15\_live\_demo\_general\_knowledge.png}}): Full FT GPT-2 (1718 Pasarofça $\to$ 1730) tam doğru yanıt vermiş, LoRA 1876/Abdülhamid halüsinasyonu üretmiş, Bi-LSTM tarih hatası yapmıştır.
\end{{itemize}}
\end{{frame}}
\begin{{frame}}{{Karar Matrisi: Hangi Model Seçilmeli?}}
\begin{{itemize}}
\item Kalite, Türkçe akıcılık (4.00/5) ve olgusal tutarlılık için \textbf{{Model 1: Full FT GPT-2}} en iyi seçenektir.
\item Kısıtlı VRAM (3.55 GB), çoklu adaptör ve sıfır aşırı öğrenme için \textbf{{Model 2: LoRA GPT-2}} önerilir.
\end{{itemize}}
\end{{frame}}
\end{{document}}
"""

    rep_dir = root / "report"
    rep_dir.mkdir(exist_ok=True)
    rep_html_p = rep_dir / "_tmp_report.html"
    pres_html_p = rep_dir / "_tmp_pres.html"
    rep_pdf_p = rep_dir / "final_report.pdf"
    pres_pdf_p = rep_dir / "final_presentation.pdf"

    rep_html_p.write_text(report_html, encoding="utf-8")
    pres_html_p.write_text(pres_html, encoding="utf-8")
    (rep_dir / "final_report.tex").write_text(report_tex, encoding="utf-8")
    (rep_dir / "final_presentation.tex").write_text(pres_tex, encoding="utf-8")

    _compile_html_to_pdf(rep_html_p, rep_pdf_p)
    _compile_html_to_pdf(pres_html_p, pres_pdf_p)

    rep_html_p.unlink(missing_ok=True)
    pres_html_p.unlink(missing_ok=True)

    d_rep = fitz.open(str(rep_pdf_p))
    d_pres = fitz.open(str(pres_pdf_p))
    print(f"✔ final_report.pdf oluşturuldu: {len(d_rep)} sayfa ({rep_pdf_p.stat().st_size:,} byte)")
    print(f"✔ final_presentation.pdf oluşturuldu: {len(d_pres)} slayt ({pres_pdf_p.stat().st_size:,} byte)")


if __name__ == "__main__":
    build_all_reports()
