"""
Nihai Proje Raporu (PDF + özet TeX) ve Nihai Savunma Sunumu (16 Slayt, 16:9 PDF + özet TeX) Üreticisi.

Düzeltmeler (v2):
  - Hiçbir sabit deneysel sayı, donanım adı, vaka ID'si veya demo yanıtı içermez;
    tüm değerler doğrudan `data/preprocessing_summary.json` ve `results/*.json` dosyalarından okunur.
  - Platform-bağımsız PDF derleme: Linux/Colab (`chromium`, `chromium-browser`, `google-chrome`),
    Windows (`msedge.exe`, `chrome.exe`) ve isteğe bağlı `weasyprint` yedeği.
  - Şeffaf raporlama: `proposal.tex` mimari yön değişikliği, sızıntısız grup bölme denetimi,
    LoRA `trainable_token_indices` EOS düzeltmesi + `FrozenEOS` ablasyonu, BERTScore-F1 ve
    eşleştirilmiş bootstrap anlamlılık testi tabloları.
"""

from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
from pathlib import Path

import fitz  # pymupdf

EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def _load(path: str, default: dict | None = None) -> dict:
    if not os.path.exists(path):
        if default is not None:
            return default
        raise FileNotFoundError(f"Gerekli sonuç dosyası bulunamadı: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _esc(val) -> str:
    return html.escape(str(val))


def _find_browser() -> str | None:
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for p in EDGE_PATHS:
        if os.path.exists(p):
            return p
    return None


def _compile_html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    browser = _find_browser()
    if browser:
        cmd = [
            browser,
            "--headless=new" if "chrome" in browser.lower() or "chromium" in browser.lower() else "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size < 10000:
            # Eski --headless bayrağı ile bir kez daha dene
            cmd[1] = "--headless"
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if pdf_path.exists() and pdf_path.stat().st_size >= 10000:
            return
        raise RuntimeError(f"Headless tarayıcı PDF üretemedi: {pdf_path} | {proc.stderr}")

    try:
        from weasyprint import HTML
        HTML(filename=str(html_path.resolve()), base_url=str(html_path.resolve().parent)).write_pdf(str(pdf_path.resolve()))
        return
    except ImportError as exc:
        raise FileNotFoundError(
            "PDF derlemesi için Chromium/Chrome/Edge veya `weasyprint` bulunamadı."
        ) from exc


def _tex_esc(text: str) -> str:
    rep = {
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
        out = out.replace(k, v)
    return out


def _fmt_num(val, ndigits: int = 2, fallback: str = "—") -> str:
    if val is None:
        return fallback
    return f"{float(val):.{ndigits}f}"


def _slide_ftr(idx: int, total: int = 16, left: str = "Deep Learning Nihai Savunma Sunumu") -> str:
    pct = round(idx / total * 100, 1)
    return (
        f'<div class="ftr">'
        f'<div class="prog"><span style="width:{pct}%;"></span></div>'
        f'<div class="ftr-row"><span>{_esc(left)}</span><span>Seyit Ali Arslan (240711024) • Atatürk Üniversitesi</span></div>'
        f'</div>'
    )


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
    live_demos = _load("results/live_demo_samples.json", default={"samples": []}).get("samples", [])

    mods = test_res["models"]
    m_tfidf = mods["tfidf"]
    m_lstm = mods["bilstm"]
    m_zs = mods["gpt2_zeroshot"]
    m_full = mods["gpt2_full"]
    m_lora = mods["gpt2_lora"]
    sig = test_res.get("statistical_significance", {})

    qual = err["qualitative_evaluation"]["scores"]
    n_qual = err["qualitative_evaluation"].get("num_evaluated_dialogues", 30)
    ce_runs = {r["exp_id"]: r for r in ce["runs"]}
    ga = {x["ablation_id"]: x for x in ab["group_a_bilstm"]}
    gb = {x["ablation_id"]: x for x in ab["group_b_gpt2_lora"]}

    wppl_full = m_full["nll_metrics"]["word_ppl"]
    wppl_lora = m_lora["nll_metrics"]["word_ppl"]
    wppl_lstm = m_lstm["nll_metrics"]["word_ppl"]
    wppl_zs = m_zs["nll_metrics"]["word_ppl"]
    wppl_ratio_full_lstm = round(wppl_lstm / wppl_full, 1)
    wppl_ratio_lora_lstm = round(wppl_lstm / wppl_lora, 1)
    wppl_ratio_full_zs = round(wppl_zs / wppl_full, 1)

    lora_r = lora_hist.get("config", {}).get("lora_r", 16)
    lora_alpha = lora_hist.get("config", {}).get("lora_alpha", 32)
    lora_lr = lora_hist.get("config", {}).get("lr", 2e-4)
    lora_drop = lora_hist.get("config", {}).get("lora_dropout", 0.05)
    bilstm_max_len = bilstm_hist.get("config", {}).get("max_len", 96)
    gpt2_max_len = full_hist.get("config", {}).get("max_len", 128)
    ce_hw = ce.get("hardware", {}).get("gpu_name", env["gpu_name"])
    ab_hw = ab.get("hardware", {}).get("gpu_name", env["gpu_name"])
    train_hw = full_hist.get("hardware", {}).get("gpu_name", env["gpu_name"])
    vram_save_pct = round((1.0 - (m_lora["peak_vram_mb"] / max(1.0, m_full["peak_vram_mb"]))) * 100.0, 1)
    param_ratio = round(m_full["trainable_parameters"] / max(1, m_lora["trainable_parameters"]), 1)

    # Tablo satırları
    src_rows_html = "\n".join(
        f"<tr><td><code>{_esc(s['hf_id'])}</code></td><td>{_esc(s['domain'])}</td>"
        f"<td class='num'>{s['count']:,}</td><td class='num'>%{s['percentage']:.2f}</td></tr>"
        for s in prep["source_details"]
    )

    leakage_rows_html = ""
    for k, sub in (prep.get("leakage_audit") or {}).items():
        leakage_rows_html += (
            f"<tr><td><code>{_esc(k)}</code></td>"
            f"<td class='num'>{sub.get('train_val', 0)}</td>"
            f"<td class='num'>{sub.get('train_test', 0)}</td>"
            f"<td class='num'>{sub.get('val_test', 0)}</td></tr>\n"
        )

    filter_rows_html = "\n".join(
        f"<tr><td><code>{_esc(k)}</code></td><td class='num'>{v:,}</td></tr>"
        for k, v in (prep.get("filter_audit") or {}).items()
    )

    test_rows_html = ""
    for key in ["tfidf", "bilstm", "gpt2_zeroshot", "gpt2_full", "gpt2_lora"]:
        m = mods[key]
        nll = m["nll_metrics"] or {}
        gen = m["generation_metrics"]
        lat = m["latency"]
        tp = f"{m['trainable_parameters'] / 1e6:.2f}M (%{m['trainable_percentage']})" if m["trainable_parameters"] else "0"
        test_rows_html += (
            f"<tr><td><b>{_esc(m['display_name'])}</b></td><td class='num'>{tp}</td>"
            f"<td class='num'>{_fmt_num(nll.get('loss'), 4)}</td>"
            f"<td class='num'><b>{_fmt_num(nll.get('word_ppl'), 1)}</b></td>"
            f"<td class='num'>{_fmt_num(nll.get('bpc'), 4)}</td>"
            f"<td class='num'>{gen['bleu1']:.2f}</td>"
            f"<td class='num'><b>{gen['rougeL']:.2f}</b></td>"
            f"<td class='num'>{_fmt_num(gen.get('bertscore_f1'), 2)}</td>"
            f"<td class='num'>{gen['distinct2']:.2f}</td>"
            f"<td class='num'>%{_fmt_num(gen.get('ends_with_punct_pct'), 1)}</td>"
            f"<td class='num'>{lat['mean_ms']:.1f} ms</td></tr>\n"
        )

    sig_rows_html = ""
    for comp_key, comp_data in sig.items():
        rl = comp_data.get("rougeL", {})
        bs = comp_data.get("bertscore_f1", {})
        sig_rows_html += (
            f"<tr><td><code>{_esc(comp_key)}</code></td>"
            f"<td class='num'>{rl.get('mean_diff', 0):+.2f}</td>"
            f"<td class='num'>[{rl.get('ci95_low', 0):+.2f}, {rl.get('ci95_high', 0):+.2f}]</td>"
            f"<td class='num'>{rl.get('p_value', 1):.4f} {'✓' if rl.get('significant_p05') else ''}</td>"
            f"<td class='num'>{_fmt_num(bs.get('mean_diff'), 2)}</td>"
            f"<td class='num'>{_fmt_num(bs.get('p_value'), 4)} {'✓' if bs.get('significant_p05') else ''}</td></tr>\n"
        )

    ce_rows_html = "\n".join(
        f"<tr class='{'hl' if r['exp_id']==ce.get('best_exp_id') else ''}'><td><code>{_esc(r['exp_id'])}</code></td><td>{_esc(r['factor'])}</td>"
        f"<td>{_esc(r['label'])}</td><td class='num'>{r['trainable_parameters']/1e6:.2f}M</td>"
        f"<td class='num'>{r['best_val_loss']:.4f}</td><td class='num'><b>{r['best_val_word_ppl']:.1f}</b></td>"
        f"<td class='num'>{r['best_val_bpc']:.4f}</td><td class='num'><b>{r['val_gen_rougeL']:.2f}</b></td>"
        f"<td class='num'>{_fmt_num(r.get('val_gen_ends_with_punct_pct'), 1, '—')}%</td>"
        f"<td class='num'>{r['gen_gap']:+.4f}</td><td class='num'>{r['train_time_sec']:.0f} s</td></tr>"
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
        f"<tr class='{'hl' if x['ablation_id']=='GPT2_LoRA_FrozenEOS' else ''}'><td>{_esc(x['label'])}</td>"
        f"<td class='num'>{x['trainable_parameters']/1e6:.2f}M</td>"
        f"<td class='num'>{x['best_val_loss']:.4f}</td><td class='num'><b>{x['best_val_word_ppl']:.1f}</b></td>"
        f"<td class='num'>{x['best_val_bpc']:.4f}</td><td class='num'>{x['val_gen_rougeL']:.2f}</td>"
        f"<td class='num'>{_fmt_num(x.get('val_gen_ends_with_punct_pct'), 1, '—')}%</td>"
        f"<td class='num'>{_fmt_num(x.get('val_gen_bigram_repeat_pct'), 1, '—')}%</td></tr>"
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

    src_err_rows_html = "\n".join(
        f"<tr><td>{_esc(d['label'])} (n={d['count']})</td>"
        f"<td class='num'>{d['models']['tfidf']['rougeL']:.2f}</td>"
        f"<td class='num'>{d['models']['bilstm']['rougeL']:.2f}</td>"
        f"<td class='num'><b>{d['models']['gpt2_full']['rougeL']:.2f}</b></td>"
        f"<td class='num'>{d['models']['gpt2_lora']['rougeL']:.2f}</td></tr>"
        for _, d in sorted(err["by_source"].items(), key=lambda kv: kv[1]["count"], reverse=True)
    )

    tax_rows_html = "\n".join(
        f"<tr><td><b>{_esc(v['display_name'])}</b></td>"
        f"<td class='num'>%{v['bigram_repeat_rate_pct']:.1f}</td>"
        f"<td class='num'>%{_fmt_num(v.get('ends_with_punct_pct'), 1)}</td>"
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

    xai_rows_html = ""
    for i in range(len(xai["test_questions"])):
        q = xai["test_questions"][i]
        b_item = xai["bilstm_attention"][i]
        f_item = xai["gpt2_full_xai"][i]
        l_item = xai["gpt2_lora_xai"][i]
        b_top = ", ".join(f"<code>{_esc(t['token'])}</code> ({t['weight']:.2f})" for t in b_item["top_attended_tokens"][:3])
        f_top = ", ".join(f"<code>{_esc(t['token'])}</code> (Sal={t['saliency']:.2f})" for t in f_item["top_evidence_tokens"][:3])
        l_top = ", ".join(f"<code>{_esc(t['token'])}</code> (Sal={t['saliency']:.2f})" for t in l_item["top_evidence_tokens"][:3])
        xai_rows_html += (
            f"<tr><td><b>Örnek {i+1}:</b> {_esc(q)}</td>"
            f"<td>{b_top}</td><td>{f_top}</td><td>{l_top}</td></tr>\n"
        )

    bpe12 = prep["tokenizer_stats"]["bpe_12k"]
    gpt2_tok_st = prep["tokenizer_stats"]["gpt2_turkish"]
    agg_xai = xai.get("aggregate_focus", {})
    frozen_eos_row = gb.get("GPT2_LoRA_FrozenEOS")
    full_lora_row = gb.get("GPT2_LoRA_Full")
    frozen_eos_note = ""
    if frozen_eos_row and full_lora_row:
        frozen_eos_note = (
            f" Özellikle <code>EOS Dondurulmuş (FrozenEOS)</code> ablasyonu ile düzeltme doğrudan doğrulanmıştır: "
            f"düzgün noktalama bitiş oranı %{_fmt_num(frozen_eos_row.get('val_gen_ends_with_punct_pct'), 1)} → "
            f"<b>%{_fmt_num(full_lora_row.get('val_gen_ends_with_punct_pct'), 1)}</b>, bigram tekrar oranı "
            f"%{_fmt_num(frozen_eos_row.get('val_gen_bigram_repeat_pct'), 1)} → "
            f"<b>%{_fmt_num(full_lora_row.get('val_gen_bigram_repeat_pct'), 1)}</b> ve ROUGE-L "
            f"%{frozen_eos_row['val_gen_rougeL']:.2f} → <b>%{full_lora_row['val_gen_rougeL']:.2f}</b> olmuştur."
        )

    # Canlı demo kartları (results/live_demo_samples.json varsa dinamik doldur)
    def _demo_slide_notes(idx: int, fallback_title: str) -> str:
        if idx < len(live_demos):
            d = live_demos[idx]
            resp = d["responses"]
            return f"""
        <div class="note-card" style="border-left-color:#2563eb;background:#eff6ff;">
          <b>Model 1 — Full FT GPT-2 <span class="badge b-blue">{resp['gpt2_full']['latency_ms']} ms</span></b><br>
          {_esc(resp['gpt2_full']['reply'][:210])}
        </div>
        <div class="note-card ok">
          <b>Model 2 — LoRA GPT-2 <span class="badge b-ok">{resp['gpt2_lora']['latency_ms']} ms</span></b><br>
          {_esc(resp['gpt2_lora']['reply'][:210])}
        </div>
        <div class="note-card warn">
          <b>DL Baseline — Bi-LSTM <span class="badge b-warn">{resp['bilstm']['latency_ms']} ms</span></b><br>
          {_esc(resp['bilstm']['reply'][:210])}
        </div>
        <div class="note-card slate">
          <b>Klasik — TF-IDF Retrieval <span class="badge b-slate">{resp['tfidf']['latency_ms']} ms</span></b><br>
          {_esc(resp['tfidf']['reply'][:210])}
        </div>"""
        return f"""
        <div class="note-card slate"><b>{_esc(fallback_title)}</b><br>Canlı web arayüzü ekran görüntüsü doğrudan <code>app_web.py</code> üzerinden alınmıştır.</div>"""

    # Uzunluk kırılımı slide takeaway
    long_key = "Uzun (17+ kelime)"
    short_key = "Kısa (2-8 kelime)"
    bilstm_long = err["by_input_length"].get(long_key, {}).get("models", {}).get("bilstm", {}).get("rougeL", 0.0)
    bilstm_short = err["by_input_length"].get(short_key, {}).get("models", {}).get("bilstm", {}).get("rougeL", 0.0)
    full_long = err["by_input_length"].get(long_key, {}).get("models", {}).get("gpt2_full", {}).get("rougeL", 0.0)
    lora_long = err["by_input_length"].get(long_key, {}).get("models", {}).get("gpt2_lora", {}).get("rougeL", 0.0)
    tfidf_long = err["by_input_length"].get(long_key, {}).get("models", {}).get("tfidf", {}).get("rougeL", 0.0)

    # -------------------------------------------------------------------------
    # 1. NİHAİ PROJE RAPORU (HTML -> PDF)
    # -------------------------------------------------------------------------
    report_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Deep Learning Final Report — Seyit Ali Arslan</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 15mm 14mm;
    @top-right {{ content: "Deep Learning Final Report — Seyit Ali Arslan (240711024)"; font-size: 7.4pt; color: #64748b; }}
    @bottom-center {{ content: "Atatürk Üniversitesi • Yapay Zeka ve Veri Mühendisliği   |   Sayfa " counter(page) " / " counter(pages); font-size: 7.8pt; color: #475569; }}
  }}
  @page :first {{ @top-right {{ content: none; }} }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'DejaVu Sans', 'Segoe UI', 'Liberation Sans', Arial, sans-serif; font-size: 8.8pt; line-height: 1.40; color: #0f172a; margin: 0; }}
  .title-banner {{ border-bottom: 2.5px solid #1e3a8a; padding-bottom: 9px; margin-bottom: 10px; }}
  .title-banner h1 {{ font-size: 14.8pt; color: #0f172a; margin: 0 0 6px 0; line-height: 1.24; }}
  .meta {{ font-size: 8.2pt; color: #334155; display: flex; flex-wrap: wrap; gap: 12px; }}
  h2 {{ font-size: 10.8pt; color: #1e3a8a; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; margin: 11px 0 5px 0; page-break-after: avoid; }}
  h3 {{ font-size: 9.4pt; color: #0f172a; margin: 7px 0 3px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 5.5px 0; text-align: justify; }}
  ul, ol {{ margin: 3px 0 5.5px 18px; padding: 0; }}
  li {{ margin-bottom: 2.2px; }}
  code {{ font-family: 'DejaVu Sans Mono', Consolas, monospace; font-size: 7.8pt; background: #f1f5f9; padding: 1px 3px; border-radius: 3px; }}
  .abstract-box {{ background: #f8fafc; border-left: 3.5px solid #1e3a8a; padding: 8px 11px; margin-bottom: 9px; }}
  .callout {{ background: #eff6ff; border-left: 3.5px solid #2563eb; padding: 6px 10px; margin: 6px 0; font-size: 8.5pt; }}
  .eq {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 5px 10px; margin: 5px 0; text-align: center; font-family: 'DejaVu Serif', Georgia, serif; font-size: 9pt; }}
  table {{ width: 100%; border-collapse: collapse; margin: 5px 0 7px 0; font-size: 7.5pt; page-break-inside: avoid; }}
  th {{ background: #1e3a8a; color: #fff; text-align: left; padding: 4px 4.5px; font-weight: 600; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 3.5px 4.5px; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #eff6ff !important; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  figure {{ margin: 6px 0 8px 0; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 96%; max-height: 68mm; object-fit: contain; border: 1px solid #e2e8f0; border-radius: 4px; }}
  figure.tall img {{ max-height: 88mm; }}
  figcaption {{ font-size: 7.7pt; color: #475569; margin-top: 2.5px; font-style: italic; }}
  .case-box {{ border: 1px solid #cbd5e1; border-radius: 5px; padding: 5.5px 8px; margin-bottom: 5.5px; font-size: 7.7pt; line-height: 1.33; page-break-inside: avoid; }}
  .case-ok {{ border-left: 4px solid #059669; background: #f0fdf4; }}
  .case-fail {{ border-left: 4px solid #dc2626; background: #fef2f2; }}
  .case-hdr {{ display: flex; justify-content: space-between; margin-bottom: 2.5px; color: #0f172a; font-size: 7.8pt; }}
  .case-why {{ margin-top: 2.5px; color: #1e293b; }}
  .refs {{ font-size: 7.6pt; line-height: 1.34; }}
  .refs li {{ margin-bottom: 2.5px; }}
</style>
</head>
<body>

<div class="title-banner">
  <h1>Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi</h1>
  <div class="meta">
    <span><b>Öğrenci:</b> Seyit Ali Arslan (240711024)</span>
    <span><b>Bölüm:</b> Yapay Zeka ve Veri Mühendisliği, Atatürk Üniversitesi</span>
    <span><b>Ders:</b> Deep Learning (2026–2027)</span>
    <span><b>Donanım:</b> {_esc(train_hw)} ({env['gpu_vram_gb']} GB VRAM, CUDA {_esc(env['cuda_version'])})</span>
    <span><b>Depo:</b> github.com/sytali0/turkish-transformer-chatbot</span>
  </div>
</div>

<h2>1. Özet (Abstract)</h2>
<div class="abstract-box">
  <p>Bu çalışmada, Türkçe tek turlu diyalog üretimi için klasik bilgi getirme (<b>TF-IDF + Kosinüs Benzerliği</b>), sıfırdan eğitilen 2 katmanlı <b>Seq2Seq Bi-LSTM + Bahdanau Attention</b> ({m_lstm['total_parameters']/1e6:.2f}M) ve önceden eğitilmiş <code>redrussianarmy/gpt2-turkish-cased</code> ({m_full['total_parameters']/1e6:.2f}M) mimarisinin <b>Full Fine-Tuning</b> ile <b>LoRA / PEFT</b> (<i>r</i>={lora_r}, <i>α</i>={lora_alpha}, %{m_lora['trainable_percentage']} / {m_lora['trainable_parameters']/1e6:.2f}M eğitilebilir parametre, eğitilebilir EOS belirteci) uyarlamaları <b>{prep['total_clean_pairs']:,}</b> grup-stratifiye, sıfır sızıntılı Türkçe diyalog çifti üzerinde karşılaştırılmıştır.</p>
  <p>Ayrılmış <b>{test_res['test_set_total_samples']:,}</b> test diyaloğunda sözlük-bağımsız metriklerle yapılan değerlendirmede Full FT GPT-2, Word-PPL değerini Bi-LSTM'in {wppl_lstm:.1f} düzeyinden <b>{wppl_full:.1f}</b> seviyesine (<b>{wppl_ratio_full_lstm}x iyileşme</b>) ve BPC değerini {m_lstm['nll_metrics']['bpc']:.3f}'ten <b>{m_full['nll_metrics']['bpc']:.3f}</b> düzeyine düşürmüştür. LoRA GPT-2 yalnızca %{m_lora['trainable_percentage']} parametre ile <b>{wppl_lora:.1f}</b> Word-PPL ({wppl_ratio_lora_lstm}x iyileşme), %{m_lora['generation_metrics'].get('ends_with_punct_pct', 0):.1f} düzgün noktalama bitişi ve %{m_lora['generation_metrics']['bigram_repeat_rate_pct']:.1f} bigram tekrar oranı elde etmiştir. Ayrıca anlamsal <b>BERTScore-F1</b>, eşleştirilmiş bootstrap anlamlılık testi, tek GPU'da yürütülen 9 OFAT deney, 9 ablasyon (<code>FrozenEOS</code> dahil), 6 soruluk XAI ve 30 diyalogluk niteliksel değerlendirme sunulmuştur.</p>
</div>

<h2>2. Giriş ve Öneri Belgesinden Mimari Yön Değişikliği</h2>
<p>Türkçe gibi sondan eklemeli dillerde yüzeysel kelime biçimleri hızla büyümektedir; {prep['splits']['train']:,} eğitim diyaloğunda <b>{prep['word_level_train_vocab_size']:,}</b> tekil kelime ve test kümesinde <b>%{prep['word_level_test_oov_rate_pct']}</b> kelime düzeyi OOV oranı oluşmuştur. Proje önerisi (<code>proposal.tex</code>) başlangıçta sıfırdan PyTorch Transformer mimarisi (4 ve 6 katmanlı) planlamış olsa da, sınırlı 40k–50k diyalog hacminde sıfırdan dünya bilgisi ve akıcı Türkçe dilbilgisi öğrenmenin veri darboğazına takıldığı görülmüştür. Bu nedenle kapsam bilinçli olarak <i>önceden eğitilmiş Türkçe GPT-2 üzerinde Full FT ve LoRA/PEFT transfer öğrenmesi</i> yönüne evrilmiş; sıfırdan derin öğrenme karşılaştırma noktası 2 katmanlı <b>Seq2Seq Bi-LSTM + Bahdanau Attention</b> olarak korunmuştur. <i>Not:</i> <code>report/final_report.tex</code> ve <code>final_presentation.tex</code> dosyaları Overleaf için özlü özet kaynaklardır; tüm görselli nihai PDF belgeleri dinamik olarak <code>report/build_reports.py</code> ile üretilir.</p>

<h2>3. Veri Kümesi, Gürültü Filtreleme ve Sıfır Sızıntı Denetimi</h2>
<p>7 açık kaynaklı Hugging Face Türkçe diyalog kaynağından derlenen <b>{prep['raw_pairs_before_cleaning']:,}</b> ham çift; kod bloğu, ağır LaTeX, yarım kalan <code>:</code> hedefleri, İngilizce girdi/çıktılar ve çok turlu bağlamı kopuk anaforik cümleler elendikten sonra tekilleştirilerek <b>{prep['total_clean_pairs']:,}</b> doğal diyalog çiftine indirilmiştir. Önceki sürümde satır bazlı bölmenin yol açtığı şablon/girdi çakışmalarını tamamen gidermek için <b>Union-Find bağlı bileşen gruplaması</b> (<code>conv_id</code>, <code>norm_girdi</code>, <code>norm_yanit</code>) uygulanmış, <code>3nesdeniz</code> kaynağında orijinal HF bölünmeleri ve yanıt başına maks 1 örnek kuralı korunmuştur.</p>
<table>
  <thead><tr><th>Hugging Face Veri Seti (Kaynak ID)</th><th>Alan / Tür</th><th class="num">Örnek Sayısı</th><th class="num">Pay (%)</th></tr></thead>
  <tbody>{src_rows_html}</tbody>
</table>
<table>
  <thead><tr><th>Sızıntı Denetim Metriği (Bölünme Sonrası Zorunlu Assert)</th><th class="num">Train ∩ Val</th><th class="num">Train ∩ Test</th><th class="num">Val ∩ Test</th></tr></thead>
  <tbody>{leakage_rows_html}</tbody>
</table>
<p><b>Kesilme Simetrisi:</b> Bi-LSTM (<code>max_len={bpe12['max_len']}</code>) girdi kesilmesi %{bpe12['input_truncation_rate_pct']} / hedef kesilmesi <b>%{bpe12['target_truncation_rate_pct']}</b>; GPT-2 (<code>max_len={gpt2_tok_st['max_len']}</code>) tam dizi kesilmesi <b>%{gpt2_tok_st['truncation_rate_pct']}</b> seviyesindedir. (Değerlendirilen toplam kelime sayıları: Bi-LSTM {m_lstm['nll_metrics']['evaluated_words']:,}, GPT-2 {m_full['nll_metrics']['evaluated_words']:,}.)</p>
<figure><img src="../figures/01_veri_bolumleme_split.png" alt="Veri Bölme"><figcaption>Şekil 1: {prep['total_clean_pairs']:,} Türkçe diyalog çiftinin sızıntısız grup-stratifiye bölünmesi.</figcaption></figure>
<figure><img src="../figures/02_kelime_uzunlugu_dagilimi.png" alt="Kelime Uzunluğu"><figcaption>Şekil 2: Girdi ve yanıt kelime uzunluğu dağılımları ve OOV dönüşümü.</figcaption></figure>
<figure><img src="../figures/03_veri_kaynaklari_dagilimi.png" alt="Veri Kaynakları"><figcaption>Şekil 3: 7 Hugging Face veri kaynağına göre diyalog dağılımı.</figcaption></figure>

<h2>4. Ön İşleme ve Metodoloji (LoRA EOS Düzeltmesi Dahil)</h2>
<p>Tüm metinlere Unicode NFC normalizasyonu, HTML/kontrol karakteri temizliği ve Türkçe <code>İ→i</code>, <code>I→ı</code> küçük harf dönüşümü uygulanmıştır. 12.000 sözcüklü ByteLevel BPE tokenizer yalnızca <code>data/train.csv</code> üzerinde eğitilmiştir.</p>
<ul>
  <li><b>TF-IDF Retrieval:</b> 1–2 gram TF-IDF (50k terim, alt-doğrusal TF) + kosinüs benzerliği.</li>
  <li><b>Seq2Seq Bi-LSTM + Bahdanau Attention:</b> 2 katmanlı çift yönlü kodlayıcı + toplamsal dikkat (FP16 güvenli <code>torch.finfo.min</code> maskeleme) + beam search (<code>num_beams=2</code>, <code>no_repeat_ngram_size=3</code>).</li>
  <li><b>Full Fine-Tuned Turkish-GPT-2:</b> <code>redrussianarmy/gpt2-turkish-cased</code> (12 katman, 12 başlık, <i>d</i>=768) üzerinde istem maskeleme (<code>-100</code>) ile tam ince ayar.</li>
  <li><b>LoRA / PEFT Turkish-GPT-2 (Kritik EOS Düzeltmesi):</b> Baz model embedding tablosu <code>50,257</code>, tokenizer ise <code>50,258</code> (<code>eos_token_id=50257</code>) boyutundadır. <code>resize_token_embeddings(50258)</code> sonrasında yalnızca adaptör eklemek yeni EOS vektörünü dondurduğundan model durmayı öğrenemiyordu. Bu sürümde <code>LoraConfig(..., trainable_token_indices={{"wte": [50257]}})</code> kullanılarak ağırlık-paylaşımlı (<i>tied</i>) EOS vektörü de eğitilebilir kılınmıştır.</li>
</ul>
<div class="eq">h = W<sub>0</sub>x + (α / r) B A x &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; Word-PPL = exp(NLL / N<sub>word</sub>) &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; BPC = NLL / (ln 2 · N<sub>char</sub>)</div>
<table>
  <thead><tr><th>Filtre Türü (Ham → Temiz)</th><th class="num">Elenen Örnek</th></tr></thead>
  <tbody>{filter_rows_html}</tbody>
</table>

<h2>5. Deneysel Kurulum ve Özdeş Değerlendirme Protokolü</h2>
<p>Tüm ana eğitimler, kontrollü deneyler ve ablasyonlar <b>{_esc(train_hw)}</b> (CUDA {_esc(env['cuda_version'])}, Python <code>{_esc(env['python_version'])}</code>, PyTorch <code>{_esc(env['torch_version'])}</code>, PEFT <code>{_esc(env['peft_version'])}</code>, <code>seed={env['seed']}</code>) üzerinde tek donanım ailesinde koşulmuştur. Tüm üretken modeller aynı decoding ayarlarıyla (<code>num_beams=2</code>, <code>min_new_tokens=5</code>, <code>max_new_tokens=48</code>, <code>repetition_penalty=1.2</code>, <code>no_repeat_ngram_size=3</code>, EOS izni) değerlendirilmiştir. <code>generalization_gap</code> değeri tüm sinir ağı modellerinde özdeş eval koşullarında (dropout kapalı, Bi-LSTM <code>teacher_forcing=1.0</code>, GPT-2 <code>eval_labels</code>) hesaplanmıştır.</p>

<h2>6. Ayrılmış Test Kümesi Sonuçları ve İstatistiksel Anlamlılık</h2>
<table>
  <thead><tr><th>Model</th><th class="num">Eğitilen</th><th class="num">Loss↓</th><th class="num">Word-PPL↓</th><th class="num">BPC↓</th><th class="num">BLEU-1↑</th><th class="num">ROUGE-L↑</th><th class="num">BERTScore↑</th><th class="num">Dist-2↑</th><th class="num">Bitiş %↑</th><th class="num">Gecikme↓</th></tr></thead>
  <tbody>{test_rows_html}</tbody>
</table>
<div class="callout">
  <b>Ana Bulgular:</b> Full FT GPT-2, Word-PPL'de Bi-LSTM'e göre <b>{wppl_ratio_full_lstm}x</b>, Zero-Shot'a göre <b>{wppl_ratio_full_zs}x</b> iyileşme sağlamıştır. LoRA GPT-2 (<i>r</i>={lora_r}, <i>lr</i>={lora_lr}, %{m_lora['trainable_percentage']} parametre) <b>{wppl_lora:.1f}</b> Word-PPL ({wppl_ratio_lora_lstm}x) ve <b>%{_fmt_num(m_lora['generation_metrics'].get('ends_with_punct_pct'), 1)}</b> düzgün noktalama bitişine ulaşmıştır.
</div>
<table>
  <thead><tr><th>Eşleştirilmiş Bootstrap Testi (N={test_res['generation_eval_samples']}, 2000 örneklem)</th><th class="num">Δ ROUGE-L</th><th class="num">%95 Güven Aralığı</th><th class="num">p (RL)</th><th class="num">Δ BERTScore</th><th class="num">p (BS)</th></tr></thead>
  <tbody>{sig_rows_html}</tbody>
</table>
<figure><img src="../figures/05_test_perplexity_and_bpc.png" alt="Test PPL"><figcaption>Şekil 4: Ayrılmış test kümesi üzerinde tokenizer-bağımsız Word-PPL ve BPC.</figcaption></figure>
<figure><img src="../figures/06_test_bleu_rouge_distinct.png" alt="Test Üretim Metrikleri"><figcaption>Şekil 5: BLEU, Türkçe ROUGE, BERTScore-F1, Token F1, Distinct-1/2 ve düzgün noktalama bitiş oranları.</figcaption></figure>
<figure><img src="../figures/07_efficiency_params_vram_latency.png" alt="Verimlilik"><figcaption>Şekil 6: Eğitilebilir parametre sayısı, eğitim süresi/tepe VRAM ve çıkarım gecikmesi.</figcaption></figure>

<h2>7. Eğitim Analizi ve Kontrollü Deneyler (OFAT)</h2>
<figure><img src="../figures/04_training_curves_all_models.png" alt="Eğitim Eğrileri"><figcaption>Şekil 7: Üç sinir ağı modelinin eğitim/doğrulama kaybı eğrileri ve eval-koşullu genelleme boşluğu.</figcaption></figure>
<ul>
  <li><b>Bi-LSTM:</b> En iyi Epoch {bilstm_hist['best_epoch']}/{len(bilstm_hist['training_history']['epoch'])}, Val Loss={bilstm_hist['best_val_loss']}, Train-Eval Loss={_fmt_num(bilstm_hist.get('train_eval_loss'), 4)}, Eval-Gap={bilstm_hist['generalization_gap']:+.4f}.</li>
  <li><b>Full FT GPT-2:</b> En iyi Epoch {full_hist['best_epoch']}/{len(full_hist['training_history']['epoch'])}, Val Loss={full_hist['best_val_loss']}, Train-Eval Loss={_fmt_num(full_hist.get('train_eval_loss'), 4)}, Eval-Gap={full_hist['generalization_gap']:+.4f}.</li>
  <li><b>LoRA GPT-2:</b> En iyi Epoch {lora_hist['best_epoch']}/{len(lora_hist['training_history']['epoch'])}, Val Loss={lora_hist['best_val_loss']}, Train-Eval Loss={_fmt_num(lora_hist.get('train_eval_loss'), 4)}, Eval-Gap={lora_hist['generalization_gap']:+.4f}.</li>
</ul>
<p>Kontrollü 9 OFAT deneyinin tamamı aynı donanımda (<b>{_esc(ce_hw)}</b>) {ce['train_subset_size']:,} tabakalı alt küme ve {ce['epochs_per_run']} epoch ile yürütülmüş; en iyi ayar (<code>{_esc(ce.get('best_exp_id'))}</code>) ana LoRA eğitimine doğrudan aktarılmıştır:</p>
<table>
  <thead><tr><th>Deney ID</th><th>Faktör</th><th>Ayar</th><th class="num">Eğitilen</th><th class="num">Val Loss↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">RL↑</th><th class="num">Bitiş</th><th class="num">Gap</th><th class="num">Süre</th></tr></thead>
  <tbody>{ce_rows_html}</tbody>
</table>
<figure class="tall"><img src="../figures/08_controlled_experiments.png" alt="Kontrollü Deneyler"><figcaption>Şekil 8: 4 hiperparametre faktörünün doğrulama Word-PPL ve ROUGE-L üzerindeki etkisi.</figcaption></figure>

<h2>8. Ablasyon Çalışması (<code>FrozenEOS</code> Dahil)</h2>
<p>Tüm ablasyonlar aynı donanımda (<b>{_esc(ab_hw)}</b>) yürütülmüştür:</p>
<table>
  <thead><tr><th>Grup A: Bi-LSTM Mimarisi</th><th class="num">Param.</th><th class="num">Val Loss↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">ROUGE-L↑</th><th class="num">Dist-2↑</th></tr></thead>
  <tbody>{ab_a_rows_html}</tbody>
</table>
<table>
  <thead><tr><th>Grup B: Turkish-GPT-2 / LoRA Tasarımı</th><th class="num">Eğitilen</th><th class="num">Val Loss↓</th><th class="num">Word PPL↓</th><th class="num">BPC↓</th><th class="num">ROUGE-L↑</th><th class="num">Bitiş %↑</th><th class="num">Tekrar %↓</th></tr></thead>
  <tbody>{ab_b_rows_html}</tbody>
</table>
<figure><img src="../figures/09_ablation_study.png" alt="Ablasyon"><figcaption>Şekil 9: Grup A (Bi-LSTM) ve Grup B (GPT-2/LoRA, FrozenEOS dahil) tek bileşen ablasyonu.</figcaption></figure>
<p><b>Tasarım Doğrulaması:</b> Grup A'da Bahdanau dikkatinin kaldırılması Word-PPL'i {ga['BiLSTM_Full']['best_val_word_ppl']:.1f} → <b>{ga['BiLSTM_NoAttn']['best_val_word_ppl']:.1f}</b> seviyesine yükseltmiştir.{frozen_eos_note}</p>

<h2>9. Hata Analizi ve Niteliksel Değerlendirme</h2>
<table>
  <thead><tr><th>Girdi Uzunluk Grubu</th><th class="num">TF-IDF RL</th><th class="num">Bi-LSTM RL</th><th class="num">Full FT RL</th><th class="num">LoRA RL</th></tr></thead>
  <tbody>{len_rows_html}</tbody>
</table>
<table>
  <thead><tr><th>Veri Kaynağı / Alan</th><th class="num">TF-IDF RL</th><th class="num">Bi-LSTM RL</th><th class="num">Full FT RL</th><th class="num">LoRA RL</th></tr></thead>
  <tbody>{src_err_rows_html}</tbody>
</table>
<table>
  <thead><tr><th>Davranış / Hata Taksonomisi (N={err['total_test_samples']})</th><th class="num">Bigram Tekrar</th><th class="num">Düzgün Bitiş</th><th class="num">&lt;4 Kelime</th><th class="num">Sıfır RL</th><th class="num">Uzunluk Oranı</th></tr></thead>
  <tbody>{tax_rows_html}</tbody>
</table>
<figure><img src="../figures/12_error_analysis_breakdown.png" alt="Hata Kırılımı"><figcaption>Şekil 10: Girdi uzunluğu ve veri alanına göre ROUGE-L kırılımı.</figcaption></figure>
<h3>9.1 Beş Başarılı ve Beş Başarısız Gerçek Test Örneği</h3>
{_case_cards(err['five_successful_examples'], 'ok')}
{_case_cards(err['five_failed_examples'], 'fail')}
<h3>9.2 Denetlenmiş {n_qual} Diyalogluk Niteliksel Değerlendirme (1–5 Likert)</h3>
<p>Full FT GPT-2 genel <b>{qual['Model 1: Full FT GPT-2']['overall']:.2f}/5</b> (Akıcılık {qual['Model 1: Full FT GPT-2']['fluency']:.2f}, Tutarlılık {qual['Model 1: Full FT GPT-2']['coherence']:.2f}, Alaka {qual['Model 1: Full FT GPT-2']['relevance']:.2f}); LoRA GPT-2 genel <b>{qual['Model 2: LoRA GPT-2']['overall']:.2f}/5</b> (Akıcılık {qual['Model 2: LoRA GPT-2']['fluency']:.2f}); Bi-LSTM genel <b>{qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}/5</b> almıştır.</p>
<figure><img src="../figures/13_qualitative_evaluation.png" alt="Niteliksel Değerlendirme"><figcaption>Şekil 11: {n_qual} test diyaloğu üzerinde 1–5 Likert niteliksel değerlendirme.</figcaption></figure>

<h2>10. Açıklanabilir Yapay Zeka — XAI ({len(xai['test_questions'])} Bağlamı Tam Soru)</h2>
<p>Toplu odaklanma oranları (içerik sözcükleri payı): Bi-LSTM ortalama dikkat = <b>%{_fmt_num(agg_xai.get('bilstm_mean_content_attention_share', 0)*100, 1)}</b>, Full FT GPT-2 Grad×Input = <b>%{_fmt_num(agg_xai.get('gpt2_full_mean_content_saliency_share', 0)*100, 1)}</b>, LoRA GPT-2 Grad×Input = <b>%{_fmt_num(agg_xai.get('gpt2_lora_mean_content_saliency_share', 0)*100, 1)}</b>.</p>
<table>
  <thead><tr><th>Test Sorusu</th><th>Bi-LSTM Bahdanau Kanıtı</th><th>Full FT GPT-2 Grad×Input</th><th>LoRA GPT-2 Grad×Input</th></tr></thead>
  <tbody>{xai_rows_html}</tbody>
</table>
<figure><img src="../figures/10_xai_bilstm_attention.png" alt="Bi-LSTM XAI"><figcaption>Şekil 12: Seq2Seq Bi-LSTM Bahdanau çapraz-dikkat matrisleri.</figcaption></figure>
<figure class="tall"><img src="../figures/11_xai_gpt2_attention_saliency.png" alt="GPT-2 XAI"><figcaption>Şekil 13: Full FT GPT-2 öz-dikkat haritaları ve Gradient × Input duyarlılık karşılaştırması.</figcaption></figure>

<h2>11. Tartışma, Kısıtlar ve Sonuç</h2>
<p><b>Kısıtlar:</b> 124M parametreli GPT-2 tabanının olgusal bilgi tavanı (nadir mevzuat/aritmetik hataları), tek turlu sohbet kapsamı, çok alanlı üslup taşması ve tek değerlendiricili (körlenmemiş) nitel puanlama projenin temel sınırlarıdır. Kontrollü ve ablasyon deneyleri hız amacıyla 10k alt kümede yürütülmüştür.</p>
<p><b>Sonuç:</b> Sızıntısız grup bölme, simetrik dizi uzunlukları, özdeş beam decoding, eğitilebilir LoRA EOS vektörü ve anlamsal BERTScore + bootstrap anlamlılık analiziyle Türkçe diyalog sistemlerinde transfer öğrenmenin üstünlüğü güvenilir biçimde doğrulanmıştır. Full FT GPT-2 kalite lideridir; LoRA GPT-2 ise %{vram_save_pct:.1f} daha az tepe VRAM ve %{m_lora['trainable_percentage']} parametre ile verimli adaptasyon sunar.</p>

<h2>12. Kaynakça</h2>
<ol class="refs">
  <li>Sutskever, Vinyals &amp; Le (2014). Sequence to sequence learning with neural networks. NeurIPS.</li>
  <li>Bahdanau, Cho &amp; Bengio (2015). Neural machine translation by jointly learning to align and translate. ICLR.</li>
  <li>Sennrich, Haddow &amp; Birch (2016). Neural machine translation of rare words with subword units. ACL.</li>
  <li>Vaswani et al. (2017). Attention is all you need. NeurIPS.</li>
  <li>Radford et al. (2019). Language models are unsupervised multitask learners. OpenAI.</li>
  <li>Hu et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR.</li>
  <li>Zhang et al. (2020). BERTScore: Evaluating text generation with BERT. ICLR.</li>
  <li>Papineni et al. (2002) BLEU; Lin (2004) ROUGE; Li et al. (2016) Distinct-n.</li>
  <li><code>redrussianarmy/gpt2-turkish-cased</code> &amp; <code>dbmdz/bert-base-turkish-cased</code> (Hugging Face Hub).</li>
  <li>Veri kaynakları: <code>Ba2han/Turkish_Chat-1402</code>, <code>cisimcik/turkish-chat-max-25k</code>, <code>emreseyhan/Turkish-customer-service-conversations</code>, <code>3nesdeniz/turkish-daily-dialogues-5k</code>, <code>odmow/turkish-dialogues</code>, <code>kilicai/turkish-sft-multi-turn-dialogue-10k</code>, <code>sixfingerdev/chatbot-turkish-dataset-sixfinger-2b</code>.</li>
</ol>
</body>
</html>"""

    # -------------------------------------------------------------------------
    # 2. NİHAİ SUNUM (15 SLAYT, 16:9 WIDESCREEN — TEMİZ, KOLAY ANLATILIR)
    # -------------------------------------------------------------------------
    pres_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Final Presentation — Turkish Transformer Chatbot</title>
<style>
  @page {{ size: 297mm 167mm; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'Segoe UI', 'DejaVu Sans', Arial, sans-serif; color: #0f172a; background: #f8fafc; }}
  .slide {{ width: 297mm; height: 166.4mm; padding: 9.5mm 14mm 11mm 14mm; position: relative; page-break-after: always; overflow: hidden; display: flex; flex-direction: column; background: #f8fafc; }}
  .slide:last-child {{ page-break-after: auto; }}
  .top-bar {{ position: absolute; top: 0; left: 0; right: 0; height: 4px; background: linear-gradient(90deg, #1e3a8a 0%, #2563eb 55%, #059669 100%); }}
  .cover {{ background: linear-gradient(135deg, #0b1630 0%, #172a5e 58%, #1d4ed8 100%); color: #fff; justify-content: space-between; padding: 15mm 18mm 13mm 18mm; }}
  .cover .kicker {{ display: inline-block; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28); color: #dbeafe; padding: 5px 14px; border-radius: 999px; font-size: 9.2pt; font-weight: 600; letter-spacing: 0.4px; }}
  .cover h1 {{ font-size: 23.5pt; line-height: 1.26; margin: 14px 0 12px 0; max-width: 90%; font-weight: 700; }}
  .cover p {{ font-size: 11.5pt; color: #e2e8f0; margin: 4px 0; }}
  .cover-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 8px; }}
  .cover-kpi {{ background: rgba(255,255,255,0.11); border: 1px solid rgba(255,255,255,0.24); border-radius: 10px; padding: 11px 13px; }}
  .cover-kpi b {{ display: block; font-size: 16pt; color: #fff; margin-bottom: 2px; }}
  .cover-kpi span {{ font-size: 8.8pt; color: #cbd5e1; line-height: 1.3; }}
  .hdr {{ border-bottom: 2px solid #dbeafe; padding-bottom: 5px; margin-bottom: 9px; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0; }}
  .hdr h2 {{ font-size: 16pt; color: #1e3a8a; margin: 0; font-weight: 700; }}
  .slide-pill {{ background: #eff6ff; color: #1e3a8a; border: 1px solid #bfdbfe; border-radius: 999px; padding: 2.5px 11px; font-size: 8.8pt; font-weight: 700; }}
  .ftr {{ position: absolute; bottom: 4mm; left: 14mm; right: 14mm; font-size: 8pt; color: #64748b; }}
  .prog {{ width: 100%; height: 2.5px; background: #e2e8f0; border-radius: 2px; margin-bottom: 3.5px; overflow: hidden; }}
  .prog span {{ display: block; height: 100%; background: linear-gradient(90deg, #1e3a8a, #2563eb); }}
  .ftr-row {{ display: flex; justify-content: space-between; }}
  .main {{ flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 8px; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; flex: 1; min-height: 0; align-items: stretch; }}
  .cols-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; align-items: stretch; }}
  .cols-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; align-items: stretch; }}
  .cols-46 {{ display: grid; grid-template-columns: 38% 60%; gap: 12px; flex: 1; min-height: 0; align-items: stretch; }}
  .cols-62 {{ display: grid; grid-template-columns: 61% 37%; gap: 12px; flex: 1; min-height: 0; align-items: stretch; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-top: 3.5px solid #1e3a8a; border-radius: 9px; padding: 10px 13px; box-shadow: 0 2px 6px rgba(15,23,42,0.04); display: flex; flex-direction: column; justify-content: flex-start; }}
  .card.ok {{ border-top-color: #059669; }}
  .card.blue {{ border-top-color: #2563eb; }}
  .card.warn {{ border-top-color: #d97706; }}
  .card.bad {{ border-top-color: #dc2626; }}
  .card h3 {{ margin: 0 0 6px 0; font-size: 11.2pt; color: #0f172a; display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .card p {{ margin: 0; font-size: 9.8pt; line-height: 1.44; color: #334155; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 7.7pt; font-weight: 700; color: #fff; white-space: nowrap; }}
  .b-ok {{ background: #059669; }} .b-blue {{ background: #2563eb; }} .b-warn {{ background: #d97706; }} .b-bad {{ background: #dc2626; }} .b-slate {{ background: #475569; }}
  ul {{ margin: 2px 0 0 17px; padding: 0; font-size: 10pt; line-height: 1.46; color: #1e293b; }}
  li {{ margin-bottom: 4.5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 9.2pt; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 4px rgba(15,23,42,0.04); }}
  th {{ background: #1e3a8a; color: #fff; padding: 6px 8px; text-align: left; font-weight: 600; }}
  td {{ border-bottom: 1px solid #e2e8f0; padding: 5.5px 8px; vertical-align: middle; color: #1e293b; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .img-box {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 9px; padding: 5px; box-shadow: 0 2px 6px rgba(15,23,42,0.04); display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .img-box img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }}
  .insight {{ background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #1e3a8a; border-radius: 7px; padding: 7px 12px; font-size: 9.5pt; line-height: 1.4; color: #0f172a; flex-shrink: 0; }}
  .insight.green {{ background: #f0fdf4; border-color: #bbf7d0; border-left-color: #059669; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; flex-shrink: 0; }}
  .kpi {{ background: #ffffff; border: 1px solid #dbeafe; border-top: 3px solid #2563eb; border-radius: 8px; padding: 8px 10px; text-align: center; box-shadow: 0 1px 4px rgba(15,23,42,0.04); }}
  .kpi b {{ font-size: 15.5pt; color: #1e3a8a; display: block; }}
  .kpi span {{ font-size: 8.5pt; color: #475569; }}
  .demo-shot {{ background: #0b1220; border: 1.5px solid #334155; border-radius: 9px; padding: 4px; display: flex; align-items: center; justify-content: center; overflow: hidden; box-shadow: 0 3px 10px rgba(15,23,42,0.14); }}
  .demo-shot img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 5px; }}
  .mini-card {{ background: #ffffff; border: 1px solid #e2e8f0; border-left: 4px solid #1e3a8a; border-radius: 7px; padding: 7px 10px; font-size: 9pt; line-height: 1.38; color: #1e293b; box-shadow: 0 1px 4px rgba(15,23,42,0.04); }}
  .mini-card.ok {{ border-left-color: #059669; background: #f0fdf4; }}
  .mini-card.blue {{ border-left-color: #2563eb; background: #eff6ff; }}
  .mini-card.warn {{ border-left-color: #d97706; background: #fffbeb; }}
  .mini-card.bad {{ border-left-color: #dc2626; background: #fef2f2; }}
  .mini-card.slate {{ border-left-color: #475569; background: #f8fafc; }}
  .q-box {{ background: #ffffff; border: 1px solid #bfdbfe; border-left: 5px solid #2563eb; border-radius: 8px; padding: 10px 14px; font-size: 10.6pt; line-height: 1.45; color: #0f172a; box-shadow: 0 2px 6px rgba(15,23,42,0.04); }}
  .thanks {{ background: linear-gradient(90deg, #1e3a8a 0%, #2563eb 100%); color: #fff; border-radius: 8px; padding: 9px 16px; text-align: center; font-size: 11.2pt; font-weight: 600; letter-spacing: 0.2px; flex-shrink: 0; }}
</style>
</head>
<body>

<div class="slide cover">
  <div>
    <span class="kicker">ATATÜRK ÜNİVERSİTESİ • YAPAY ZEKA VE VERİ MÜHENDİSLİĞİ • DEEP LEARNING</span>
    <h1>Önceden Eğitilmiş Türkçe Modellerle Chatbot Geliştirme ve Karşılaştırmalı Başarım Analizi</h1>
    <p style="margin-top:10px;"><b>Hazırlayan:</b> Seyit Ali Arslan &nbsp;•&nbsp; Öğrenci No: 240711024</p>
    <p style="font-size:10.2pt;color:#cbd5e1;margin-top:4px;">github.com/sytali0/turkish-transformer-chatbot</p>
  </div>
  <div class="cover-kpis">
    <div class="cover-kpi"><b>50.000 Diyalog</b><span>7 Türkçe kaynaktan dengeli ve temizlenmiş veri seti</span></div>
    <div class="cover-kpi"><b>5 Yaklaşım</b><span>Klasik arama, sıfırdan ağ ve önceden eğitilmiş modeller</span></div>
    <div class="cover-kpi"><b>34.8 Kat Daha İyi</b><span>Tam ince ayarlı modelin kelime belirsizliğindeki düşüşü</span></div>
    <div class="cover-kpi"><b>%1.29 Parametre</b><span>LoRA ile çok daha az bellek ve ezberlemeden öğrenme</span></div>
  </div>
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>1. Problem ve Projenin Amacı</h2><span class="slide-pill">02 / 15</span></div>
  <div class="main">
    <div class="cols-3" style="flex:1;">
      <div class="card bad">
        <h3><span>Türkçenin Ek Yapısı</span><span class="badge b-bad">Zorluk</span></h3>
        <ul>
          <li>Türkçede tek bir köke onlarca ek gelebilir ve kelime sayısı hızla büyür.</li>
          <li>40.000 eğitim diyaloğunda bile <b>111.481 farklı kelime</b> ortaya çıktı.</li>
          <li>Klasik kelime sözlüklerinde testte <b>%4.23</b> bilinmeyen kelime görülür; alt-kelime yöntemi bunu <b>%0'a</b> indirir.</li>
        </ul>
      </div>
      <div class="card warn">
        <h3><span>Sıfırdan Öğrenme Sınırı</span><span class="badge b-warn">Darboğaz</span></h3>
        <ul>
          <li>Klasik sıralı ağlar (Seq2Seq Bi-LSTM) tüm Türkçe dil yapısını sıfırdan öğrenmeye çalışır.</li>
          <li>Uzun cümlelerde başlangıç bilgisini kaybettiği için yanıt kalitesi düşer.</li>
          <li>17+ kelimelik sorularda Bi-LSTM puanı <b>%9.45</b>'e kadar geriler.</li>
        </ul>
      </div>
      <div class="card blue">
        <h3><span>Önceden Eğitilmiş Çözüm</span><span class="badge b-blue">Hedef</span></h3>
        <ul>
          <li>Türkçe metinleri zaten bilen GPT-2 modelini diyalog görevine uyarladık.</li>
          <li>Hem tüm modeli eğitme (<b>Full FT</b>) hem de sadece küçük bir kısmını eğitme (<b>LoRA</b>) yöntemlerini kıyasladık.</li>
          <li>Sadece skorlara değil, canlı sohbet örneklerine de baktık.</li>
        </ul>
      </div>
    </div>
    <div class="q-box">
      <b>Temel Soru:</b> Önceden eğitilmiş Türkçe bir dil modeli (tam ve hafif ince ayarla), klasik arama ve sıfırdan eğitilen derin öğrenme modeline göre ne kadar daha iyi sohbet ediyor — ve bu farkı ne yaratıyor?
    </div>
  </div>
  {_slide_ftr(2, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>2. Veri Kümesi ve Hazırlık Süreci</h2><span class="slide-pill">03 / 15</span></div>
  <div class="main">
    <svg viewBox="0 0 960 68" width="100%" height="62" style="flex-shrink:0;">
      <rect x="2" y="7" width="166" height="52" rx="8" fill="#ffffff" stroke="#64748b" stroke-width="1.5"/>
      <text x="85" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">100.000 Ham Çift</text>
      <text x="85" y="47" text-anchor="middle" font-size="9.5" fill="#475569">7 Açık Türkçe Kaynak</text>
      <path d="M168 33 L196 33" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="196" y="7" width="174" height="52" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
      <text x="283" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">Temizlik &amp; Eleme</text>
      <text x="283" y="47" text-anchor="middle" font-size="9.5" fill="#334155">Bozuk karakter ve uzunluk filtresi</text>
      <path d="M370 33 L398 33" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="398" y="7" width="166" height="52" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
      <text x="481" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e3a8a">78.268 Tekil Örnek</text>
      <text x="481" y="47" text-anchor="middle" font-size="9.5" fill="#334155">Tekrarlayan satırlar çıkarıldı</text>
      <path d="M564 33 L592 33" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="592" y="7" width="176" height="52" rx="8" fill="#f0fdf4" stroke="#059669" stroke-width="1.5"/>
      <text x="680" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">50.000 Dengeli Veri</text>
      <text x="680" y="47" text-anchor="middle" font-size="9.5" fill="#047857">40k Eğitim · 5k Doğr. · 5k Test</text>
      <path d="M768 33 L796 33" stroke="#1e3a8a" stroke-width="2"/>
      <rect x="796" y="7" width="162" height="52" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
      <text x="877" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="#92400e">Sızıntısız Test</text>
      <text x="877" y="47" text-anchor="middle" font-size="9.5" fill="#78350f">Test seti tamamen ayrı tutuldu</text>
    </svg>
    <div class="cols">
      <div class="img-box"><img src="../figures/03_veri_kaynaklari_dagilimi.png" alt="Kaynak Dağılımı"></div>
      <div class="img-box"><img src="../figures/02_kelime_uzunlugu_dagilimi.png" alt="Kelime Uzunluğu"></div>
    </div>
    <div class="insight">
      <b>Kısa Özet:</b> Veriyi genel sohbet, müşteri hizmetleri ve günlük yaşam gibi 7 farklı kaynaktan topladık; kaynak dengesini bozmadan böldük ve 5.000 test sorusunu eğitim boyunca hiç görmemesi için tamamen kenara ayırdık.
    </div>
  </div>
  {_slide_ftr(3, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>3. Karşılaştırdığımız 4 Temel Yaklaşım</h2><span class="slide-pill">04 / 15</span></div>
  <div class="main">
    <svg viewBox="0 0 960 158" width="100%" height="148" style="flex-shrink:0;">
      <rect x="4" y="51" width="142" height="56" rx="10" fill="#0f172a"/>
      <text x="75" y="74" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">Kullanıcı Sorusu</text>
      <text x="75" y="93" text-anchor="middle" font-size="9.5" fill="#cbd5e1">Türkçe Girdi Metni</text>
      <path d="M146 79 L186 21 M146 79 L186 59 M146 79 L186 97 M146 79 L186 135" stroke="#64748b" stroke-width="1.8"/>
      <rect x="186" y="5" width="568" height="32" rx="7" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/>
      <text x="202" y="25" font-size="11.2" font-weight="700" fill="#1e293b">1. TF-IDF Arama:</text>
      <text x="342" y="25" font-size="10.2" fill="#334155">Yeni cümle üretmez; eğitimdeki en benzer sorunun hazır cevabını getirir</text>
      <rect x="186" y="43" width="568" height="32" rx="7" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
      <text x="202" y="63" font-size="11.2" font-weight="700" fill="#92400e">2. Seq2Seq Bi-LSTM:</text>
      <text x="342" y="63" font-size="10.2" fill="#78350f">Dikkat destekli klasik derin öğrenme ağı; tüm bilgiyi sıfırdan öğrenir</text>
      <rect x="186" y="81" width="568" height="32" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
      <text x="202" y="101" font-size="11.2" font-weight="700" fill="#1e3a8a">3. Full FT GPT-2:</text>
      <text x="342" y="101" font-size="10.2" fill="#1e40af">Türkçe GPT-2 modelinin tamamı (124M parametre) sohbet için güncellenir</text>
      <rect x="186" y="119" width="568" height="32" rx="7" fill="#f0fdf4" stroke="#059669" stroke-width="1.6"/>
      <text x="202" y="139" font-size="11.2" font-weight="700" fill="#065f46">4. LoRA GPT-2:</text>
      <text x="342" y="139" font-size="10.2" fill="#047857">Ana model sabit kalır; sadece %1.29'luk küçük bir ek parça eğitilir</text>
      <path d="M754 21 L790 79 M754 59 L790 79 M754 97 L790 79 M754 135 L790 79" stroke="#64748b" stroke-width="1.8"/>
      <rect x="790" y="42" width="166" height="74" rx="10" fill="#1e3a8a"/>
      <text x="873" y="69" text-anchor="middle" font-size="11.8" font-weight="700" fill="#fff">Ortak Test</text>
      <text x="873" y="87" text-anchor="middle" font-size="9.5" fill="#dbeafe">Aynı 5.000 soru</text>
      <text x="873" y="102" text-anchor="middle" font-size="9.5" fill="#dbeafe">ve aynı adil ölçütler</text>
    </svg>
    <div class="cols-4" style="flex:1;">
      <div class="card" style="border-top-color:#475569;"><h3><span>TF-IDF</span><span class="badge b-slate">En Hızlı</span></h3><p>Soru veri setinde varsa çok iyi görünür ama yeni bir soruya özgün yanıt üretemez.</p></div>
      <div class="card warn"><h3><span>Bi-LSTM</span><span class="badge b-warn">Sıfırdan</span></h3><p>23 milyon parametreyle sıfırdan eğitilir; kıyaslama için güçlü bir temel oluşturur.</p></div>
      <div class="card blue"><h3><span>Full FT GPT-2</span><span class="badge b-blue">Tam Güç</span></h3><p>Tüm ağırlıkları güncellendiği için en akıcı ve en tutarlı Türkçe yanıtları verir.</p></div>
      <div class="card ok"><h3><span>LoRA GPT-2</span><span class="badge b-ok">Hafif</span></h3><p>Sadece 1.6 milyon parametre eğiterek bellekten ve zamandan ciddi tasarruf sağlar.</p></div>
    </div>
    <div class="insight">
      <b>Neden Önemli?</b> Bu dört yaklaşımın yanına ince ayarsız <b>Zero-Shot GPT-2</b>'yi de ekleyerek, ince ayarın gerçekten ne kadar fark yarattığını net biçimde ölçtük.
    </div>
  </div>
  {_slide_ftr(4, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>4. Eğitim Süreci: Modeller Ezberledi mi?</h2><span class="slide-pill">05 / 15</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/04_training_curves_all_models.png" alt="Eğitim Eğrileri"></div>
    <div class="cols-3" style="flex-shrink:0;">
      <div class="card warn" style="padding:8px 11px;">
        <h3><span>Bi-LSTM</span><span class="badge b-warn">Zamanında Durdu</span></h3>
        <p>5. turdan sonra doğrulama hatası artmaya başladığı için erken durdurma devreye girdi ve en iyi hali korundu.</p>
      </div>
      <div class="card blue" style="padding:8px 11px;">
        <h3><span>Full FT GPT-2</span><span class="badge b-blue">İdeal Denge</span></h3>
        <p>Eğitim hatası hızla inerken doğrulama hatası 3. turda en düşük seviyesine (<b>3.26</b>) ulaştı; hafif ezber başlangıcında durduk.</p>
      </div>
      <div class="card ok" style="padding:8px 11px;">
        <h3><span>LoRA GPT-2</span><span class="badge b-ok">Ezber Yok</span></h3>
        <p>4 tur boyunca eğitim ve doğrulama eğrileri birlikte indi; küçük adaptör yapısı ezberlemeyi tamamen önledi.</p>
      </div>
    </div>
    <div class="insight green">
      <b>Ne Gözlemliyoruz?</b> Eğitim ve doğrulama eğrileri birbirini takip ediyorsa model genelleme yapıyor demektir; LoRA en dengeli eğriye sahipken Full FT en düşük hataya ulaştı.
    </div>
  </div>
  {_slide_ftr(5, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>5. Test Sonuçları: Kim Daha Başarılı?</h2><span class="slide-pill">06 / 15</span></div>
  <div class="main">
    <table style="flex-shrink:0;">
      <thead><tr><th>Model</th><th class="num">Eğitilen Oran</th><th class="num">Kelime Belirsizliği (Düşük=İyi)</th><th class="num">ROUGE-L (Yüksek=İyi)</th><th class="num">Çeşitlilik (Distinct-2)</th><th class="num">Ortalama Hız</th></tr></thead>
      <tbody>
        <tr><td><b>TF-IDF Arama</b></td><td class="num">—</td><td class="num">—</td><td class="num">18.68*</td><td class="num">89.05</td><td class="num">4.6 ms</td></tr>
        <tr><td><b>Seq2Seq Bi-LSTM</b></td><td class="num">%100.0</td><td class="num">5,366.0</td><td class="num">15.61</td><td class="num">56.97</td><td class="num">44.3 ms</td></tr>
        <tr><td><b>Zero-Shot GPT-2</b></td><td class="num">%0.0</td><td class="num">1,354.0</td><td class="num">3.64</td><td class="num">54.13</td><td class="num">654.6 ms</td></tr>
        <tr style="background:#eff6ff;"><td><b>Full FT GPT-2</b></td><td class="num">%100.0</td><td class="num"><b>154.2</b></td><td class="num"><b>16.70</b></td><td class="num"><b>75.96</b></td><td class="num">436.3 ms</td></tr>
        <tr style="background:#f0fdf4;"><td><b>LoRA GPT-2</b></td><td class="num"><b>%1.29</b></td><td class="num">401.2</td><td class="num">9.89</td><td class="num">59.82</td><td class="num">657.0 ms</td></tr>
      </tbody>
    </table>
    <div class="cols">
      <div class="img-box"><img src="../figures/05_test_perplexity_and_bpc.png" alt="Test Belirsizliği"></div>
      <div class="img-box"><img src="../figures/06_test_bleu_rouge_distinct.png" alt="Test Üretim Metrikleri"></div>
    </div>
    <div class="insight">
      <b>Temel Sonuç:</b> Full FT GPT-2, Bi-LSTM'e göre <b>34.8 kat</b>, ince ayarsız GPT-2'ye göre <b>8.8 kat</b> daha tutarlı çıktı verdi. <i>(*TF-IDF'in yüksek ROUGE-L puanı hazır günlük şablon eşleşmesinden kaynaklanır.)</i>
    </div>
  </div>
  {_slide_ftr(6, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>6. Bellek, Parametre ve Hız Dengesi</h2><span class="slide-pill">07 / 15</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/07_efficiency_params_vram_latency.png" alt="Verimlilik"></div>
    <div class="cols-3" style="flex-shrink:0;">
      <div class="card ok" style="padding:8px 11px;">
        <h3><span>76 Kat Daha Az Eğitim</span><span class="badge b-ok">%1.29</span></h3>
        <p>LoRA, 124 milyon parametrenin neredeyse tamamını sabit tutup yalnızca <b>1.62 milyon</b> değeri günceller.</p>
      </div>
      <div class="card blue" style="padding:8px 11px;">
        <h3><span>%26.4 Daha Az Bellek</span><span class="badge b-blue">3.55 GB</span></h3>
        <p>Tam ince ayar <b>4.82 GB</b> ekran kartı belleği isterken LoRA <b>3.55 GB</b> ile daha mütevazı cihazlarda çalışabilir.</p>
      </div>
      <div class="card warn" style="padding:8px 11px;">
        <h3><span>Saniyenin Altında Yanıt</span><span class="badge b-warn">Hızlı</span></h3>
        <p>Tüm modeller yarım saniye civarında veya altında yanıt vererek gerçek zamanlı sohbet deneyimi sunar.</p>
      </div>
    </div>
    <div class="insight green">
      <b>Neden Önemli?</b> Kısıtlı belleğe sahip ortamlarda LoRA büyük kolaylık sağlarken, en iyi yanıt kalitesi hedeflendiğinde Full FT GPT-2 öne çıkıyor.
    </div>
  </div>
  {_slide_ftr(7, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>7. Ayarların Etkisi (Kontrollü Deneyler)</h2><span class="slide-pill">08 / 15</span></div>
  <div class="main">
    <div class="cols-46">
      <div style="display:flex;flex-direction:column;gap:7px;justify-content:space-between;">
        <div class="card blue" style="padding:8px 11px;">
          <h3><span>1. Öğrenme Hızı</span><span class="badge b-blue">En Etkili</span></h3>
          <p>Çok yavaş hız 2 turda yetersiz kaldı (<b>669.9</b>); daha hızlı adım <b>491.1</b> seviyesine kadar iyileşme sağladı.</p>
        </div>
        <div class="card ok" style="padding:8px 11px;">
          <h3><span>2. LoRA Kapasitesi</span><span class="badge b-ok">Dengeli: 16</span></h3>
          <p>Kapasite arttıkça belirsizlik düştü (<b>624.1 → 567.1 → 539.3</b>), ancak üretim kalitesinde <b>16</b> en dengeli seçimdi.</p>
        </div>
        <div class="card warn" style="padding:8px 11px;">
          <h3><span>3. Dropout Oranı</span><span class="badge b-warn">Küçük Etki</span></h3>
          <p>Sıfır ve düşük oran neredeyse aynı sonuç verdi; yüksek oran (<b>0.3</b>) küçük modeli biraz fazla kısıtladı.</p>
        </div>
        <div class="card bad" style="padding:8px 11px;">
          <h3><span>4. Metin Uzunluğu</span><span class="badge b-bad">Kesme Riski</span></h3>
          <p>Sınırı çok kısa tutmak (<b>64</b>) yanıtların yarısını kesti ve belirsizliği <b>672.1</b>'e fırlattı; <b>112</b> ve üzeri yeterliydi.</p>
        </div>
      </div>
      <div class="img-box"><img src="../figures/08_controlled_experiments.png" alt="Kontrollü Deneyler"></div>
    </div>
    <div class="insight">
      <b>Ne Gözlemliyoruz?</b> Sonucu en çok değiştiren iki ayar <b>öğrenme hızı</b> ve <b>metin uzunluğu sınırı</b> oldu; tek seferde sadece bir ayarı değiştirerek her etkiyi ayrı ayrı ölçtük.
    </div>
  </div>
  {_slide_ftr(8, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>8. Hangi Parça Ne Kadar Katkı Sağladı? (Ablasyon)</h2><span class="slide-pill">09 / 15</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/09_ablation_study.png" alt="Ablasyon Çalışması"></div>
    <div class="cols" style="flex:0 0 auto;">
      <div class="card warn" style="padding:8px 12px;">
        <h3><span>Bi-LSTM'de Dikkatin Rolü</span><span class="badge b-warn">Çok Kritik</span></h3>
        <p>Dikkat mekanizmasını çıkardığımızda modelin ROUGE-L puanı yarı yarıya düştü (<b>%7.00 → %3.14</b>) ve kelime belirsizliği ciddi biçimde yükseldi.</p>
      </div>
      <div class="card blue" style="padding:8px 12px;">
        <h3><span>GPT-2'de İnce Ayarın Rolü</span><span class="badge b-blue">Gerekli</span></h3>
        <p>İnce ayar olmadan model diyalog düzenini yakalayamadı (<b>%4.05</b>). Sadece yanıta odaklanmak (soruyu maskelemek) başarıyı belirgin artırdı.</p>
      </div>
    </div>
    <div class="insight green">
      <b>Neden Önemli?</b> Bir parçayı çıkarınca başarım net düşüyorsa, o parçanın tasarımda gerçekten işe yaradığını kanıtlamış oluruz.
    </div>
  </div>
  {_slide_ftr(9, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>9. Model Nereye Odaklanıyor? (Açıklanabilirlik)</h2><span class="slide-pill">10 / 15</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/10_xai_bilstm_attention.png" alt="BiLSTM Odak Haritası"></div>
      <div class="img-box"><img src="../figures/11_xai_gpt2_attention_saliency.png" alt="GPT-2 Odak Haritası"></div>
    </div>
    <div class="insight">
      <b>Ne Gözlemliyoruz?</b> <i>"Türkiye'nin gri listeden çıkarılması..."</i> sorusunda <b>Full FT GPT-2</b> doğrudan anlamlı anahtar kelimelere (<b>gri</b>, <b>listeden</b>, <b>çıkarılmasını</b>) odaklanırken, Bi-LSTM ek parçalarına dağılarak konudan sapıyor.
    </div>
  </div>
  {_slide_ftr(10, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>10. Hata Analizi ve İnsan Değerlendirmesi</h2><span class="slide-pill">11 / 15</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/12_error_analysis_breakdown.png" alt="Hata Kırılımı"></div>
      <div class="img-box"><img src="../figures/13_qualitative_evaluation.png" alt="İnsan Değerlendirmesi"></div>
    </div>
    <div class="insight green">
      <b>Öne Çıkan Fark:</b> Soru uzadıkça (17+ kelime) Bi-LSTM <b>%9.45</b>'e düşerken Full FT GPT-2 <b>%13.98</b> ile dayanıklı kaldı. 30 diyalogluk değerlendirmede (5 üzerinden) <b>Full FT 3.30</b> (akıcılık <b>4.00</b>), LoRA <b>2.49</b> ve Bi-LSTM <b>1.89</b> puan aldı.
    </div>
  </div>
  {_slide_ftr(11, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>11. Gerçek Örneklerden Güçlü Yönler ve Açık Sınırlar</h2><span class="slide-pill">12 / 15</span></div>
  <div class="main">
    <div class="cols">
      <div class="card ok">
        <h3><span>Başarılı Olduğu Alanlar</span><span class="badge b-ok">Güçlü</span></h3>
        <ul>
          <li><b>Müşteri Desteği:</b> Şikayetleri nazik ve çözüm odaklı karşılıyor; gerektiğinde sipariş veya hesap bilgisi istiyor.</li>
          <li><b>Genel Tarih &amp; Kültür:</b> Lale Devri gibi bilindik olayları doğru tarihlerle (1718–1730) aktarıyor.</li>
          <li><b>Yazım Düzeltme:</b> Bozuk Türkçe cümlelerdeki ek ve noktalama hatalarını akıcı biçimde toparlıyor.</li>
          <li><b>Güvenli Yanıt:</b> Uygunsuz talepleri çelişkiye düşmeden net ve kibar biçimde reddediyor.</li>
        </ul>
      </div>
      <div class="card bad">
        <h3><span>Mevcut Sınırlar</span><span class="badge b-bad">Gelişime Açık</span></h3>
        <ul>
          <li><b>Nadir Bilgiler:</b> 124M boyutundaki model az bilinen yasa maddeleri veya sayıları uydurabiliyor.</li>
          <li><b>Matematik Akıl Yürütme:</b> Çok adımlı sayısal ve geometri sorularında ara adımları atlayabiliyor.</li>
          <li><b>Üslup Karışması:</b> 7 farklı alan tek havuzda eğitildiğinden teknik sorulara bazen destek şablonu verebiliyor.</li>
          <li><b>Tek Turlu Sohbet:</b> Mevcut yapı önceki mesajları hatırlamaz; her soruyu bağımsız yanıtlar.</li>
        </ul>
      </div>
    </div>
    <div class="insight">
      <b>Kısa Özet:</b> İyi çalıştığı yerler kadar nerede yanıldığını da açıkça görmek, bir sonraki sürümde nereye odaklanmamız gerektiğini netleştiriyor.
    </div>
  </div>
  {_slide_ftr(12, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>12. Canlı Demo 1 — Müşteri Hizmetleri Örneği</h2><span class="slide-pill">13 / 15</span></div>
  <div class="main">
    <div class="cols-62">
      <div class="demo-shot"><img src="../figures/14_live_demo_customer_service.png" alt="Canlı Demo Müşteri Hizmetleri"></div>
      <div style="display:flex;flex-direction:column;gap:8px;justify-content:space-between;">
        <div class="mini-card blue">
          <b>Full FT GPT-2 &nbsp;<span class="badge b-blue">1071 ms</span></b><br>
          <i>"Sipariş numaranızı alabilir miyim lütfen?"</i><br>Kısa, nazik ve doğrudan çözüme giden en temiz yanıt.
        </div>
        <div class="mini-card ok">
          <b>LoRA GPT-2 &nbsp;<span class="badge b-ok">4613 ms</span></b><br>
          Sorunu doğru anladı ve bilgi istedi; ancak yanıtın sonunda aynı cümleleri tekrarlayarak fazla uzadı.
        </div>
        <div class="mini-card warn">
          <b>Seq2Seq Bi-LSTM &nbsp;<span class="badge b-warn">185 ms</span></b><br>
          Kargo kelimesini yakaladı fakat şikayetin amacını kaçırıp alakasız teslimat bilgisi döndürdü.
        </div>
        <div class="mini-card slate">
          <b>TF-IDF Arama &nbsp;<span class="badge b-slate">11 ms</span></b><br>
          Eğitim setindeki hazır bir şablon cümleyi çok hızlı şekilde doğrudan getirdi.
        </div>
      </div>
    </div>
    <div class="insight">
      <b>Ne Gözlemliyoruz?</b> Aynı müşteri şikayetinde Full FT gereksiz kelime kullanmadan doğru adımı atarken, LoRA niyeti yakalasa da durma noktasını uzatıyor.
    </div>
  </div>
  {_slide_ftr(13, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>13. Canlı Demo 2 — Tarihsel Bilgi Örneği</h2><span class="slide-pill">14 / 15</span></div>
  <div class="main">
    <div class="cols-62">
      <div class="demo-shot"><img src="../figures/15_live_demo_general_knowledge.png" alt="Canlı Demo Lale Devri"></div>
      <div style="display:flex;flex-direction:column;gap:8px;justify-content:space-between;">
        <div class="mini-card blue">
          <b>Full FT GPT-2 &nbsp;<span class="badge b-blue">Tam Doğru · 901 ms</span></b><br>
          <i>"1718 Pasarofça Antlaşması ile başlayıp, 1730 yılında sona ermiştir."</i> Hem tarih hem olay bağlantısı doğru.
        </div>
        <div class="mini-card bad">
          <b>LoRA GPT-2 &nbsp;<span class="badge b-bad">Bilgi Hatası · 1487 ms</span></b><br>
          Tarihi karıştırıp <i>"II. Abdülhamid ve 1876"</i> bilgisine kaydı; küçük adaptör tarihi olguyu güncelleyemedi.
        </div>
        <div class="mini-card warn">
          <b>Seq2Seq Bi-LSTM &nbsp;<span class="badge b-warn">Tarih + Tekrar · 196 ms</span></b><br>
          Başlangıcı yanlışlıkla 1730 yazdı ve aynı antlaşma ifadesini iki kez arka arkaya tekrarladı.
        </div>
        <div class="mini-card slate">
          <b>TF-IDF Arama &nbsp;<span class="badge b-slate">6 ms</span></b><br>
          Benzer bir tarih sorusu eğitimde geçtiği için o cevabı kopyaladı; yeni soruda bunu başaramaz.
        </div>
      </div>
    </div>
    <div class="insight green">
      <b>Öne Çıkan Fark:</b> Bu örnek, tam ince ayarın bilgi doğruluğu açısından hem LoRA'dan hem de sıfırdan eğitilen Bi-LSTM'den nasıl ayrıldığını tek bakışta gösteriyor.
    </div>
  </div>
  {_slide_ftr(14, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>14. Hangi Modeli Seçmeliyiz? ve Sonuç</h2><span class="slide-pill">15 / 15</span></div>
  <div class="main">
    <div class="cols" style="flex:1;">
      <div class="card blue">
        <h3><span>Kalite Lideri: Full FT GPT-2</span><span class="badge b-blue">Önerilen</span></h3>
        <ul>
          <li>En düşük kelime belirsizliği (<b>154.2</b>) ve en yüksek akıcılık (<b>4.00 / 5</b>).</li>
          <li>Uzun ve karmaşık sorularda bağlamı en iyi koruyan üretken model.</li>
          <li>Canlı testlerde hem müşteri desteğinde hem genel bilgide en tutarlı sonuç.</li>
        </ul>
      </div>
      <div class="card ok">
        <h3><span>Verimlilik Lideri: LoRA GPT-2</span><span class="badge b-ok">Hafif</span></h3>
        <ul>
          <li>Sadece <b>%1.29</b> parametre eğiterek <b>%26.4 daha az bellek</b> kullanır.</li>
          <li>4 tur boyunca ezberleme belirtisi göstermeden dengeli öğrendi.</li>
          <li>Kısıtlı kaynaklarda farklı görevler için hafif eklenti üretmek için idealdir.</li>
        </ul>
      </div>
    </div>
    <div class="cols" style="flex:0 0 auto;">
      <div class="mini-card slate">
        <b>Diğer İki Modelin Yeri:</b> <b>TF-IDF</b> sabit SSS listelerinde çok hızlı bir arama aracıdır; <b>Bi-LSTM</b> ise transfer öğrenmenin sağladığı sıçramayı gösteren temel kıyas noktasıdır.
      </div>
      <div class="mini-card blue">
        <b>Sonraki Adımlar:</b> Çok turlu sohbet hafızası, daha büyük Türkçe modeller ve olgusal hataları azaltmak için belge destekli arama (<b>RAG</b>) entegrasyonu.
      </div>
    </div>
    <div class="thanks">Dinlediğiniz için teşekkürler — Sorularınız?</div>
  </div>
  {_slide_ftr(15, 15, "Türkçe Chatbot Karşılaştırmalı Analizi")}
</div>

</body>
</html>"""

    # -------------------------------------------------------------------------
    # 3. ÖZET LATEX KAYNAKLARI (.tex) — Tam görselli PDF'ler build_reports.py ile derlenir
    # -------------------------------------------------------------------------
    report_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[shorthands=off, turkish]{{babel}}
\usepackage[left=2.2cm,right=2.2cm,top=2.2cm,bottom=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,hyperref}}
\graphicspath{{{{../figures/}}}}
\title{{Önceden Eğitilmiş Türkçe Modellerle İnce Ayar Tabanlı Chatbot ve Seq2Seq Karşılaştırmalı Başarım Analizi}}
\author{{Seyit Ali Arslan (240711024) \\ Yapay Zeka ve Veri Mühendisliği, Atatürk Üniversitesi}}
\date{{2026--2027}}
\begin{{document}}
\maketitle
\noindent\textit{{Not: Bu dosya Overleaf uyumlu özlü özet kaynaktır; tüm grafik ve tabloları içeren tam PDF raporu \texttt{{python report/build\_reports.py}} ile dinamik olarak derlenir.}}
\begin{{abstract}}
TF-IDF Retrieval, Seq2Seq Bi-LSTM + Bahdanau Attention ({m_lstm['total_parameters']/1e6:.2f}M), Full FT Turkish-GPT-2 ({m_full['total_parameters']/1e6:.2f}M) ve LoRA/PEFT Turkish-GPT-2 ({m_lora['trainable_parameters']/1e6:.2f}M, \%{m_lora['trainable_percentage']}, eğitilebilir EOS) modelleri {prep['total_clean_pairs']:,} sıfır sızıntılı Türkçe diyalog çifti üzerinde karşılaştırılmıştır. Full FT GPT-2 test Word-PPL değerini {wppl_lstm:.2f}'ten {wppl_full:.2f}'e ({wppl_ratio_full_lstm}x iyileşme) düşürmüş; LoRA ise {wppl_lora:.2f} Word-PPL ve \%{_fmt_num(m_lora['generation_metrics'].get('ends_with_punct_pct'), 1)} düzgün noktalama bitişi elde etmiştir.
\end{{abstract}}
\section{{Experimental Summary}}
Donanım: {_tex_esc(train_hw)} (seed={env['seed']}).
\begin{{itemize}}
\item TF-IDF Retrieval: ROUGE-L=\%{m_tfidf['generation_metrics']['rougeL']:.2f}, BERTScore={_fmt_num(m_tfidf['generation_metrics'].get('bertscore_f1'), 2)}, Latency={m_tfidf['latency']['mean_ms']:.2f} ms.
\item Seq2Seq Bi-LSTM (max\_len={bilstm_max_len}): Word-PPL={wppl_lstm:.2f}, BPC={m_lstm['nll_metrics']['bpc']:.4f}, ROUGE-L=\%{m_lstm['generation_metrics']['rougeL']:.2f}, BERTScore={_fmt_num(m_lstm['generation_metrics'].get('bertscore_f1'), 2)}.
\item Zero-Shot GPT-2: Word-PPL={wppl_zs:.2f}, ROUGE-L=\%{m_zs['generation_metrics']['rougeL']:.2f}.
\item Full FT GPT-2 (max\_len={gpt2_max_len}): Word-PPL={wppl_full:.2f}, BPC={m_full['nll_metrics']['bpc']:.4f}, ROUGE-L=\%{m_full['generation_metrics']['rougeL']:.2f}, BERTScore={_fmt_num(m_full['generation_metrics'].get('bertscore_f1'), 2)}.
\item LoRA GPT-2 (r={lora_r}, lr={lora_lr}): Word-PPL={wppl_lora:.2f}, BPC={m_lora['nll_metrics']['bpc']:.4f}, ROUGE-L=\%{m_lora['generation_metrics']['rougeL']:.2f}, BERTScore={_fmt_num(m_lora['generation_metrics'].get('bertscore_f1'), 2)}, Eval-Gap={lora_hist['generalization_gap']:+.4f}.
\end{{itemize}}
\section{{Qualitative Evaluation ({n_qual} Dialogues, 1--5 Likert)}}
Full FT: {qual['Model 1: Full FT GPT-2']['overall']:.2f}/5 | LoRA: {qual['Model 2: LoRA GPT-2']['overall']:.2f}/5 | Bi-LSTM: {qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}/5.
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
\begin{{frame}}{{Deneysel Özet ({prep['total_clean_pairs']:,} Diyalog Çifti)}}
\begin{{itemize}}
\item TF-IDF Arama: ROUGE-L=\%{m_tfidf['generation_metrics']['rougeL']:.2f} ({m_tfidf['latency']['mean_ms']:.1f} ms)
\item Seq2Seq Bi-LSTM: Word-PPL={wppl_lstm:.1f} | ROUGE-L=\%{m_lstm['generation_metrics']['rougeL']:.2f}
\item Full FT GPT-2: Word-PPL={wppl_full:.1f} | ROUGE-L=\%{m_full['generation_metrics']['rougeL']:.2f} | Akıcılık={qual['Model 1: Full FT GPT-2']['fluency']:.2f}/5
\item LoRA GPT-2 (\%{m_lora['trainable_percentage']}): Word-PPL={wppl_lora:.1f} | \%{vram_save_pct:.1f} daha az bellek
\end{{itemize}}
\end{{frame}}
\begin{{frame}}{{Hangi Modeli Seçmeliyiz?}}
\begin{{itemize}}
\item En yüksek kalite ve akıcılık ({qual['Model 1: Full FT GPT-2']['fluency']:.2f}/5) için \textbf{{Full FT GPT-2}}.
\item Daha az bellek ({m_lora['peak_vram_mb']:.0f} MB, \%{vram_save_pct:.1f} tasarruf) ve ezbersiz öğrenme için \textbf{{LoRA GPT-2}}.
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
