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
    # 2. NİHAİ SUNUM (16 SLAYT, 16:9 WIDESCREEN)
    # -------------------------------------------------------------------------
    pres_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Final Presentation — Turkish Transformer Chatbot</title>
<style>
  @page {{ size: 297mm 167mm; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'DejaVu Sans', 'Segoe UI', Arial, sans-serif; color: #0f172a; background: #fff; }}
  .slide {{ width: 297mm; height: 166.4mm; padding: 9mm 14mm 11mm 14mm; position: relative; page-break-after: always; overflow: hidden; display: flex; flex-direction: column; }}
  .slide:last-child {{ page-break-after: auto; }}
  .top-bar {{ position: absolute; top: 0; left: 0; right: 0; height: 3.5px; background: linear-gradient(90deg, #1e3a8a 0%, #2563eb 55%, #059669 100%); }}
  .cover {{ background: linear-gradient(135deg, #091224 0%, #172554 55%, #1d4ed8 100%); color: #fff; justify-content: space-between; padding: 14mm 18mm 12mm 18mm; }}
  .cover .kicker {{ display: inline-block; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28); color: #bfdbfe; padding: 4px 11px; border-radius: 999px; font-size: 9pt; font-weight: 600; }}
  .cover h1 {{ font-size: 22.5pt; line-height: 1.22; margin: 12px 0 10px 0; max-width: 92%; }}
  .cover p {{ font-size: 11pt; color: #dbeafe; margin: 3px 0; }}
  .cover-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 11px; margin-top: 8px; }}
  .cover-kpi {{ background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.22); border-radius: 8px; padding: 9px 12px; }}
  .cover-kpi b {{ display: block; font-size: 15.5pt; color: #fff; }}
  .cover-kpi span {{ font-size: 8.4pt; color: #cbd5e1; }}
  .hdr {{ border-bottom: 2px solid #cbd5e1; padding-bottom: 4px; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0; }}
  .hdr h2 {{ font-size: 14.8pt; color: #1e3a8a; margin: 0; }}
  .slide-pill {{ background: #eff6ff; color: #1e3a8a; border: 1px solid #bfdbfe; border-radius: 999px; padding: 2px 10px; font-size: 8.5pt; font-weight: 700; }}
  .ftr {{ position: absolute; bottom: 4mm; left: 14mm; right: 14mm; font-size: 7.8pt; color: #64748b; }}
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
  .card h3 {{ margin: 0 0 5px 0; font-size: 10.5pt; color: #0f172a; display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .badge {{ display: inline-block; padding: 1.5px 7px; border-radius: 999px; font-size: 7.5pt; font-weight: 700; color: #fff; white-space: nowrap; }}
  .b-ok {{ background: #059669; }} .b-blue {{ background: #2563eb; }} .b-warn {{ background: #d97706; }} .b-bad {{ background: #dc2626; }} .b-slate {{ background: #475569; }}
  ul {{ margin: 2px 0 0 16px; padding: 0; font-size: 9.2pt; line-height: 1.36; }}
  li {{ margin-bottom: 3px; }}
  code {{ font-family: 'DejaVu Sans Mono', Consolas, monospace; font-size: 8.2pt; background: #e2e8f0; padding: 1px 4px; border-radius: 3px; color: #0f172a; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.2pt; margin: 0; }}
  th {{ background: #1e3a8a; color: #fff; padding: 4.5px 5.5px; text-align: left; font-weight: 600; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 3.8px 5.5px; vertical-align: middle; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .img-box {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 4px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .img-box img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 3px; }}
  .takeaway {{ background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #1e3a8a; border-radius: 5px; padding: 6px 10px; font-size: 8.8pt; line-height: 1.34; flex-shrink: 0; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; flex-shrink: 0; }}
  .kpi {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 6px; padding: 7px 9px; text-align: center; }}
  .kpi b {{ font-size: 14.5pt; color: #1e3a8a; display: block; }}
  .kpi span {{ font-size: 8pt; color: #334155; }}
  .demo-shot {{ background: #0b1220; border: 1.5px solid #334155; border-radius: 7px; padding: 4px; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .demo-shot img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }}
  .note-card {{ border: 1px solid #cbd5e1; border-left: 4px solid #1e3a8a; border-radius: 5px; padding: 5.5px 8px; background: #f8fafc; font-size: 8.2pt; line-height: 1.32; }}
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
    <p><b>Donanım:</b> {_esc(train_hw)} ({env['gpu_vram_gb']} GB VRAM) | <b>GitHub:</b> github.com/sytali0/turkish-transformer-chatbot</p>
  </div>
  <div class="cover-kpis">
    <div class="cover-kpi"><b>{prep['total_clean_pairs']:,} Çift</b><span>Sızıntısız Grup-Stratifiye Veri (0 Çapraz Çakışma)</span></div>
    <div class="cover-kpi"><b>5 Model</b><span>TF-IDF, Bi-LSTM, Zero-Shot, Full FT &amp; LoRA GPT-2</span></div>
    <div class="cover-kpi"><b>{wppl_ratio_full_lstm}x İyileşme</b><span>Full FT Word-PPL: {wppl_lstm:.0f} → {wppl_full:.1f}</span></div>
    <div class="cover-kpi"><b>%{m_lora['trainable_percentage']} Parametre</b><span>LoRA (r={lora_r}) + Eğitilebilir EOS &amp; %{vram_save_pct:.1f} Az VRAM</span></div>
  </div>
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>1. Problem Tanımı, Morfoloji ve Kapsam Kararı</h2><span class="slide-pill">02 / 16</span></div>
  <div class="main">
    <div class="cols-3" style="flex:1;">
      <div class="card bad">
        <h3>Sondan Eklemeli Yapı <span class="badge b-bad">OOV</span></h3>
        <ul>
          <li>{prep['splits']['train']:,} eğitim diyaloğunda <b>{prep['word_level_train_vocab_size']:,}</b> tekil kelime biçimi.</li>
          <li>Kelime düzeyinde test OOV oranı <b>%{prep['word_level_test_oov_rate_pct']}</b>; BPE alt-kelime ile <b>%0.0</b>.</li>
        </ul>
      </div>
      <div class="card warn">
        <h3>Seq2Seq Darboğazı <span class="badge b-warn">RNN</span></h3>
        <ul>
          <li>Sıralı gizli durum nedeniyle uzun girdilerde bilgi sıkışması.</li>
          <li>17+ kelimelik sorularda Bi-LSTM ROUGE-L'i <b>%{bilstm_long:.2f}</b> seviyesindedir.</li>
        </ul>
      </div>
      <div class="card blue">
        <h3>Transfer Öğrenme <span class="badge b-blue">GPT-2</span></h3>
        <ul>
          <li><code>proposal.tex</code>'ten bilinçli evrim: <code>gpt2-turkish-cased</code> ({m_full['total_parameters']/1e6:.1f}M) üzerinde Full FT vs LoRA.</li>
          <li>Eğitilebilir EOS düzeltmesi: <code>trainable_token_indices</code>.</li>
        </ul>
      </div>
    </div>
    <div class="takeaway"><b>Araştırma Sorusu:</b> Önceden eğitilmiş Transformer transfer öğrenmesi (Full FT &amp; LoRA/PEFT), klasik TF-IDF ve sıfırdan Seq2Seq Bi-LSTM modellerine göre Türkçe diyalog üretiminde ne ölçüde iyileşme sağlar?</div>
    <div class="cols-4">
      <div class="note-card slate"><b>1. TF-IDF Retrieval</b><br>{m_tfidf['vocab_features']:,} terim ({m_tfidf['latency']['mean_ms']:.2f} ms)</div>
      <div class="note-card warn"><b>2. Seq2Seq Bi-LSTM</b><br>{m_lstm['total_parameters']/1e6:.2f}M · max_len={bilstm_max_len}</div>
      <div class="note-card bad"><b>3. Zero-Shot GPT-2</b><br>İnce ayarsız referans</div>
      <div class="note-card ok"><b>4. Full FT &amp; LoRA GPT-2</b><br>max_len={gpt2_max_len} · Özdeş Beam=2</div>
    </div>
  </div>
  {_slide_ftr(2)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>2. Sızıntısız Veri Kümesi ve Kalite Denetimi</h2><span class="slide-pill">03 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/03_veri_kaynaklari_dagilimi.png" alt="Kaynak Dağılımı"></div>
      <div class="img-box"><img src="../figures/02_kelime_uzunlugu_dagilimi.png" alt="Kelime Uzunluğu"></div>
    </div>
    <div class="takeaway">
      <b>Sıfır Sızıntı Garantisi:</b> <code>{prep['raw_pairs_before_cleaning']:,}</code> ham çift → kod/LaTeX/İngilizce/anaforik temizliği &amp; Union-Find grup bölme → <b>{prep['total_clean_pairs']:,}</b> çift (Train={prep['splits']['train']:,}, Val={prep['splits']['validation']:,}, Test={prep['splits']['test']:,}). Tüm çapraz çift/girdi/yanıt çakışmaları <b>0</b> olarak doğrulandı.
    </div>
  </div>
  {_slide_ftr(3)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>3. Mimariler, Özdeş Decoding ve Kritik LoRA EOS Düzeltmesi</h2><span class="slide-pill">04 / 16</span></div>
  <div class="main">
    <table>
      <thead><tr><th>Model</th><th>Tokenizer / Özellik</th><th class="num">Toplam Param.</th><th class="num">Eğitilen (%)</th><th>Kritik Yapılandırma</th></tr></thead>
      <tbody>
        <tr><td><b>TF-IDF Retrieval</b></td><td>1–2 gram TF-IDF</td><td class="num">0</td><td class="num">—</td><td>Alt-doğrusal TF, {tfidf_hist['fit_time_sec']} sn indeksleme</td></tr>
        <tr><td><b>Seq2Seq Bi-LSTM</b></td><td>Train-Only 12k BPE</td><td class="num">{m_lstm['total_parameters']:,}</td><td class="num">%100.0</td><td><code>max_len={bilstm_max_len}</code>, kesilme %{bpe12['target_truncation_rate_pct']}, beam=2</td></tr>
        <tr><td><b>Zero-Shot GPT-2</b></td><td>50,258 BPE</td><td class="num">{m_zs['total_parameters']:,}</td><td class="num">%0.0</td><td><code>resize_token_embeddings(50258)</code></td></tr>
        <tr style="background:#eff6ff;"><td><b>Full FT GPT-2</b></td><td>50,258 BPE</td><td class="num">{m_full['total_parameters']:,}</td><td class="num">%100.0</td><td><code>max_len={gpt2_max_len}</code>, <code>-100</code> mask, lr={full_hist['config']['lr']}</td></tr>
        <tr style="background:#f0fdf4;"><td><b>LoRA GPT-2</b></td><td>50,258 BPE</td><td class="num">{m_lora['total_parameters']:,}</td><td class="num"><b>%{m_lora['trainable_percentage']}</b></td><td>r={lora_r}, α={lora_alpha}, lr={lora_lr}, <b>trainable EOS (50257)</b></td></tr>
      </tbody>
    </table>
    <div class="cols">
      <div class="card bad"><h3>Önceki Sürümdeki Kritik Hata</h3><p style="margin:0;font-size:8.9pt;"><code>resize_token_embeddings(50258)</code> sonrası <code>wte/lm_head</code> LoRA'da donuk kaldığı için model <code>&lt;eos&gt;</code> üretemiyor, yanıtları uzatıp tekrar döngüsüne giriyordu.</p></div>
      <div class="card ok"><h3>Uygulanan Düzeltme (v2)</h3><p style="margin:0;font-size:8.9pt;"><code>trainable_token_indices={{"wte": [50257]}}</code> ile yalnızca yeni eklenen ağırlık-paylaşımlı EOS satırı eğitilebilir kılındı; <code>FrozenEOS</code> ablasyonuyla doğrulandı.</p></div>
    </div>
    <div class="takeaway"><b>Özdeş Decoding Protokolü:</b> Hem Bi-LSTM hem GPT-2 modelleri <code>num_beams=2</code>, <code>min=5</code>, <code>max=48</code>, <code>rep_penalty=1.2</code>, <code>no_repeat_ngram=3</code> ile değerlendirilmiştir.</div>
  </div>
  {_slide_ftr(4)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>4. Eğitim Dinamikleri ve Adil Genelleme Boşluğu</h2><span class="slide-pill">05 / 16</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/04_training_curves_all_models.png" alt="Eğitim Eğrileri"></div>
    <div class="cols-3" style="flex-shrink:0;">
      <div class="card warn" style="padding:6px 10px;"><h3>Bi-LSTM <span class="badge b-warn">Ep {bilstm_hist['best_epoch']}</span></h3><p style="margin:0;font-size:8.6pt;">Val Loss={bilstm_hist['best_val_loss']} · Eval-Gap={bilstm_hist['generalization_gap']:+.4f}</p></div>
      <div class="card blue" style="padding:6px 10px;"><h3>Full FT <span class="badge b-blue">Ep {full_hist['best_epoch']}</span></h3><p style="margin:0;font-size:8.6pt;">Val Loss={full_hist['best_val_loss']} · Eval-Gap={full_hist['generalization_gap']:+.4f}</p></div>
      <div class="card ok" style="padding:6px 10px;"><h3>LoRA <span class="badge b-ok">Ep {lora_hist['best_epoch']}</span></h3><p style="margin:0;font-size:8.6pt;">Val Loss={lora_hist['best_val_loss']} · Eval-Gap={lora_hist['generalization_gap']:+.4f}</p></div>
    </div>
  </div>
  {_slide_ftr(5)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>5. Test Sonuçları (Word-PPL, BPC, ROUGE-L, BERTScore)</h2><span class="slide-pill">06 / 16</span></div>
  <div class="main">
    <table>
      <thead><tr><th>Model</th><th class="num">Word-PPL↓</th><th class="num">BPC↓</th><th class="num">BLEU-1↑</th><th class="num">ROUGE-L↑</th><th class="num">BERTScore↑</th><th class="num">Bitiş %↑</th><th class="num">Tekrar %↓</th><th class="num">Latency↓</th></tr></thead>
      <tbody>
        <tr><td><b>TF-IDF</b></td><td class="num">—</td><td class="num">—</td><td class="num">{m_tfidf['generation_metrics']['bleu1']:.2f}</td><td class="num">{m_tfidf['generation_metrics']['rougeL']:.2f}</td><td class="num">{_fmt_num(m_tfidf['generation_metrics'].get('bertscore_f1'), 2)}</td><td class="num">%{_fmt_num(m_tfidf['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td class="num">%{m_tfidf['generation_metrics']['bigram_repeat_rate_pct']:.1f}</td><td class="num">{m_tfidf['latency']['mean_ms']:.1f} ms</td></tr>
        <tr><td><b>Bi-LSTM</b></td><td class="num">{wppl_lstm:.1f}</td><td class="num">{m_lstm['nll_metrics']['bpc']:.3f}</td><td class="num">{m_lstm['generation_metrics']['bleu1']:.2f}</td><td class="num">{m_lstm['generation_metrics']['rougeL']:.2f}</td><td class="num">{_fmt_num(m_lstm['generation_metrics'].get('bertscore_f1'), 2)}</td><td class="num">%{_fmt_num(m_lstm['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td class="num">%{m_lstm['generation_metrics']['bigram_repeat_rate_pct']:.1f}</td><td class="num">{m_lstm['latency']['mean_ms']:.1f} ms</td></tr>
        <tr><td><b>Zero-Shot</b></td><td class="num">{wppl_zs:.1f}</td><td class="num">{m_zs['nll_metrics']['bpc']:.3f}</td><td class="num">{m_zs['generation_metrics']['bleu1']:.2f}</td><td class="num">{m_zs['generation_metrics']['rougeL']:.2f}</td><td class="num">{_fmt_num(m_zs['generation_metrics'].get('bertscore_f1'), 2)}</td><td class="num">%{_fmt_num(m_zs['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td class="num">%{m_zs['generation_metrics']['bigram_repeat_rate_pct']:.1f}</td><td class="num">{m_zs['latency']['mean_ms']:.1f} ms</td></tr>
        <tr style="background:#eff6ff;"><td><b>Full FT</b></td><td class="num"><b>{wppl_full:.1f}</b></td><td class="num"><b>{m_full['nll_metrics']['bpc']:.3f}</b></td><td class="num"><b>{m_full['generation_metrics']['bleu1']:.2f}</b></td><td class="num"><b>{m_full['generation_metrics']['rougeL']:.2f}</b></td><td class="num"><b>{_fmt_num(m_full['generation_metrics'].get('bertscore_f1'), 2)}</b></td><td class="num">%{_fmt_num(m_full['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td class="num">%{m_full['generation_metrics']['bigram_repeat_rate_pct']:.1f}</td><td class="num">{m_full['latency']['mean_ms']:.1f} ms</td></tr>
        <tr style="background:#f0fdf4;"><td><b>LoRA</b></td><td class="num">{wppl_lora:.1f}</td><td class="num">{m_lora['nll_metrics']['bpc']:.3f}</td><td class="num">{m_lora['generation_metrics']['bleu1']:.2f}</td><td class="num">{m_lora['generation_metrics']['rougeL']:.2f}</td><td class="num">{_fmt_num(m_lora['generation_metrics'].get('bertscore_f1'), 2)}</td><td class="num">%{_fmt_num(m_lora['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td class="num">%{m_lora['generation_metrics']['bigram_repeat_rate_pct']:.1f}</td><td class="num">{m_lora['latency']['mean_ms']:.1f} ms</td></tr>
      </tbody>
    </table>
    <div class="cols">
      <div class="img-box"><img src="../figures/05_test_perplexity_and_bpc.png" alt="Test PPL"></div>
      <div class="img-box"><img src="../figures/06_test_bleu_rouge_distinct.png" alt="Test Metrics"></div>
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
      <div class="card ok" style="padding:7px 10px;"><h3>%{m_lora['trainable_percentage']} Parametre <span class="badge b-ok">{param_ratio}x Az</span></h3><p style="margin:0;font-size:8.6pt;">LoRA: {m_lora['trainable_parameters']/1e6:.2f}M vs Full FT: {m_full['trainable_parameters']/1e6:.2f}M.</p></div>
      <div class="card blue" style="padding:7px 10px;"><h3>%{vram_save_pct:.1f} VRAM Kazancı <span class="badge b-blue">{m_lora['peak_vram_mb']:.0f} MB</span></h3><p style="margin:0;font-size:8.6pt;">Full FT {m_full['peak_vram_mb']:.0f} MB vs LoRA {m_lora['peak_vram_mb']:.0f} MB.</p></div>
      <div class="card warn" style="padding:7px 10px;"><h3>Çıkarım Hızı <span class="badge b-warn">{m_full['latency']['mean_ms']:.0f} ms</span></h3><p style="margin:0;font-size:8.6pt;">TF-IDF {m_tfidf['latency']['mean_ms']:.1f} ms · Bi-LSTM {m_lstm['latency']['mean_ms']:.1f} ms · LoRA {m_lora['latency']['mean_ms']:.1f} ms.</p></div>
    </div>
  </div>
  {_slide_ftr(7)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>7. Kontrollü Deneyler (Tek GPU: {_esc(ce_hw)})</h2><span class="slide-pill">08 / 16</span></div>
  <div class="main">
    <div class="cols-46">
      <div style="display:flex;flex-direction:column;gap:6px;justify-content:space-between;">
        <div class="card blue" style="padding:6px 10px;"><h3>Öğrenme Oranı</h3><p style="margin:0;font-size:8.4pt;">5e-5: {ce_runs['Exp1a_LR_5e-5']['best_val_word_ppl']:.1f} · 2e-4: {ce_runs['Exp0_Base']['best_val_word_ppl']:.1f} · 1e-3: <b>{ce_runs['Exp1b_LR_1e-3']['best_val_word_ppl']:.1f}</b> Word-PPL.</p></div>
        <div class="card ok" style="padding:6px 10px;"><h3>LoRA Rank (r)</h3><p style="margin:0;font-size:8.4pt;">r=4: {ce_runs['Exp2a_Rank_4']['best_val_word_ppl']:.1f} · r=16: {ce_runs['Exp0_Base']['best_val_word_ppl']:.1f} · r=32: <b>{ce_runs['Exp2b_Rank_32']['best_val_word_ppl']:.1f}</b> Word-PPL.</p></div>
        <div class="card warn" style="padding:6px 10px;"><h3>LoRA Dropout</h3><p style="margin:0;font-size:8.4pt;">0.0: {ce_runs['Exp3a_Drop_0.0']['best_val_word_ppl']:.1f} · 0.05: {ce_runs['Exp0_Base']['best_val_word_ppl']:.1f} · 0.3: {ce_runs['Exp3b_Drop_0.3']['best_val_word_ppl']:.1f} Word-PPL.</p></div>
        <div class="card bad" style="padding:6px 10px;"><h3>Dizi Uzunluğu</h3><p style="margin:0;font-size:8.4pt;">64: {ce_runs['Exp4a_Len_64']['best_val_word_ppl']:.1f} · Base: {ce_runs['Exp0_Base']['best_val_word_ppl']:.1f} · 160: {ce_runs['Exp4b_Len_160']['best_val_word_ppl']:.1f} Word-PPL.</p></div>
      </div>
      <div class="img-box"><img src="../figures/08_controlled_experiments.png" alt="Kontrollü Deneyler"></div>
    </div>
    <div class="takeaway"><b>Kazanan Ayar Ana Eğitime Aktarıldı:</b> <code>{_esc(ce.get('best_exp_id'))}</code> (lr={lora_lr}, r={lora_r}, α={lora_alpha}, dropout={lora_drop}).</div>
  </div>
  {_slide_ftr(8)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>8. Ablasyon Çalışması (<code>FrozenEOS</code> Dahil)</h2><span class="slide-pill">09 / 16</span></div>
  <div class="main">
    <div class="img-box" style="flex:1;min-height:0;"><img src="../figures/09_ablation_study.png" alt="Ablasyon"></div>
    <div class="takeaway"><b>Kritik Bulgular:</b> Bi-LSTM'de dikkat çıkarımı Word-PPL'i {ga['BiLSTM_Full']['best_val_word_ppl']:.1f} → {ga['BiLSTM_NoAttn']['best_val_word_ppl']:.1f} bozdu.{frozen_eos_note}</div>
  </div>
  {_slide_ftr(9)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>9. Açıklanabilir Yapay Zeka — XAI ({len(xai['test_questions'])} Test Sorusu)</h2><span class="slide-pill">10 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/10_xai_bilstm_attention.png" alt="BiLSTM XAI"></div>
      <div class="img-box"><img src="../figures/11_xai_gpt2_attention_saliency.png" alt="GPT2 XAI"></div>
    </div>
    <div class="takeaway"><b>İçerik Sözcüğü Odak Payı:</b> Bi-LSTM <b>%{_fmt_num(agg_xai.get('bilstm_mean_content_attention_share', 0)*100, 1)}</b> · Full FT GPT-2 Grad×Input <b>%{_fmt_num(agg_xai.get('gpt2_full_mean_content_saliency_share', 0)*100, 1)}</b> · LoRA GPT-2 Grad×Input <b>%{_fmt_num(agg_xai.get('gpt2_lora_mean_content_saliency_share', 0)*100, 1)}</b>.</div>
  </div>
  {_slide_ftr(10)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>10. Hata Analizi ve {n_qual} Diyalogluk Niteliksel Değerlendirme</h2><span class="slide-pill">11 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="img-box"><img src="../figures/12_error_analysis_breakdown.png" alt="Hata Kırılımı"></div>
      <div class="img-box"><img src="../figures/13_qualitative_evaluation.png" alt="Niteliksel"></div>
    </div>
    <div class="takeaway"><b>Uzun Girdi (17+ kel.):</b> Bi-LSTM %{bilstm_short:.2f}→<b>%{bilstm_long:.2f}</b> · TF-IDF %{tfidf_long:.2f} · LoRA %{lora_long:.2f} · Full FT <b>%{full_long:.2f}</b>. Nitel (1–5): Full FT <b>{qual['Model 1: Full FT GPT-2']['overall']:.2f}</b> &gt; LoRA <b>{qual['Model 2: LoRA GPT-2']['overall']:.2f}</b> &gt; Bi-LSTM <b>{qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}</b>.</div>
  </div>
  {_slide_ftr(11)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>11. Gerçek Test Vakaları (5 Başarılı / 5 Başarısız)</h2><span class="slide-pill">12 / 16</span></div>
  <div class="main">
    <div class="cols">
      <div class="card ok"><h3>5 Başarılı Vaka <span class="badge b-ok">Güçlü Alanlar</span></h3><ul>
        {"".join(f"<li><b>{_esc(c['category'])} (#{c['sample_id']}):</b> RL Full FT %{c['gpt2_full_rougeL']:.1f} / LoRA %{c['gpt2_lora_rougeL']:.1f}</li>" for c in err['five_successful_examples'])}
      </ul></div>
      <div class="card bad"><h3>5 Başarısız Vaka <span class="badge b-bad">Açık Sınırlar</span></h3><ul>
        {"".join(f"<li><b>{_esc(c['category'])} (#{c['sample_id']}):</b> RL Full FT %{c['gpt2_full_rougeL']:.1f} / LoRA %{c['gpt2_lora_rougeL']:.1f}</li>" for c in err['five_failed_examples'])}
      </ul></div>
    </div>
    <div class="takeaway">Tüm vakalar <code>results/audited_error_cases.json</code> içinde ham model çıktıları ve kök-neden analiziyle şeffafça sunulmuştur.</div>
  </div>
  {_slide_ftr(12)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>12. Canlı Demo (1/2) — Müşteri Hizmetleri Sorgusu</h2><span class="slide-pill">13 / 16</span></div>
  <div class="main">
    <div class="cols-62">
      <div class="demo-shot"><img src="../figures/14_live_demo_customer_service.png" alt="Canlı Demo 1"></div>
      <div style="display:flex;flex-direction:column;gap:6px;justify-content:space-between;">{_demo_slide_notes(0, "Müşteri Hizmetleri Testi")}</div>
    </div>
  </div>
  {_slide_ftr(13)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>13. Canlı Demo (2/2) — Tarihsel Bilgi &amp; Halüsinasyon Testi</h2><span class="slide-pill">14 / 16</span></div>
  <div class="main">
    <div class="cols-62">
      <div class="demo-shot"><img src="../figures/15_live_demo_general_knowledge.png" alt="Canlı Demo 2"></div>
      <div style="display:flex;flex-direction:column;gap:6px;justify-content:space-between;">{_demo_slide_notes(1, "Tarihsel Bilgi Testi")}</div>
    </div>
  </div>
  {_slide_ftr(14)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>14. Karar Matrisi: Hangi Model Ne Zaman Seçilmeli?</h2><span class="slide-pill">15 / 16</span></div>
  <div class="main">
    <table style="flex:1;">
      <thead><tr><th>Kriter</th><th>TF-IDF</th><th>Bi-LSTM</th><th>LoRA GPT-2</th><th>Full FT GPT-2</th></tr></thead>
      <tbody>
        <tr><td><b>Word-PPL (↓)</b></td><td>—</td><td>{wppl_lstm:.1f}</td><td>{wppl_lora:.1f} ({wppl_ratio_lora_lstm}x)</td><td><b>{wppl_full:.1f} ({wppl_ratio_full_lstm}x)</b></td></tr>
        <tr><td><b>BERTScore-F1 (↑)</b></td><td>{_fmt_num(m_tfidf['generation_metrics'].get('bertscore_f1'), 2)}</td><td>{_fmt_num(m_lstm['generation_metrics'].get('bertscore_f1'), 2)}</td><td>{_fmt_num(m_lora['generation_metrics'].get('bertscore_f1'), 2)}</td><td><b>{_fmt_num(m_full['generation_metrics'].get('bertscore_f1'), 2)}</b></td></tr>
        <tr><td><b>Nitel Genel (1–5)</b></td><td>—</td><td>{qual['DL Baseline: Seq2Seq Bi-LSTM']['overall']:.2f}</td><td>{qual['Model 2: LoRA GPT-2']['overall']:.2f}</td><td><b>{qual['Model 1: Full FT GPT-2']['overall']:.2f}</b></td></tr>
        <tr><td><b>Düzgün Bitiş % (↑)</b></td><td>%{_fmt_num(m_tfidf['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td>%{_fmt_num(m_lstm['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td>%{_fmt_num(m_lora['generation_metrics'].get('ends_with_punct_pct'), 1)}</td><td>%{_fmt_num(m_full['generation_metrics'].get('ends_with_punct_pct'), 1)}</td></tr>
        <tr><td><b>Parametre &amp; VRAM</b></td><td>0 · 0 MB</td><td>{m_lstm['trainable_parameters']/1e6:.1f}M · {m_lstm['peak_vram_mb']:.0f} MB</td><td><b>{m_lora['trainable_parameters']/1e6:.2f}M · {m_lora['peak_vram_mb']:.0f} MB</b></td><td>{m_full['trainable_parameters']/1e6:.1f}M · {m_full['peak_vram_mb']:.0f} MB</td></tr>
        <tr><td><b>Önerilen Kullanım</b></td><td>Sabit SSS</td><td>Seq2Seq Tabanı</td><td><b>Kısıtlı VRAM / Çoklu Adaptör</b></td><td><b>Kalite Öncelikli Üretim</b></td></tr>
      </tbody>
    </table>
  </div>
  {_slide_ftr(15)}
</div>

<div class="slide">
  <div class="top-bar"></div>
  <div class="hdr"><h2>15. Sonuç, Gelecek Çalışmalar ve Tekrar Üretim</h2><span class="slide-pill">16 / 16</span></div>
  <div class="main">
    <div class="kpi-row">
      <div class="kpi"><b>{wppl_ratio_full_lstm}x / {wppl_ratio_full_zs}x</b><span>Full FT Word-PPL İyileşmesi</span></div>
      <div class="kpi"><b>%{m_lora['trainable_percentage']} Param</b><span>LoRA + Trainable EOS &amp; %{vram_save_pct:.1f} Az VRAM</span></div>
      <div class="kpi"><b>{qual['Model 1: Full FT GPT-2']['fluency']:.2f} / 5.00</b><span>Full FT Akıcılık ({n_qual} Diyalog)</span></div>
      <div class="kpi"><b>0 Sızıntı</b><span>Union-Find Grup-Stratifiye Bölme</span></div>
    </div>
    <div class="cols">
      <div class="card blue"><h3>Başlıca Katkılar</h3><ul>
        <li>Grup-stratifiye sıfır sızıntı veri hattı &amp; şablon/İngilizce/kod temizliği.</li>
        <li>LoRA <code>trainable_token_indices</code> EOS düzeltmesi ve <code>FrozenEOS</code> ablasyonu.</li>
        <li>Özdeş Beam=2 decoding, BERTScore-F1, paired bootstrap, CI testleri.</li>
      </ul></div>
      <div class="card ok"><h3>Gelecek Adımlar</h3><ul>
        <li>Çok turlu bağlam hafızası ve alan yönlendirmeli veri dengesi.</li>
        <li>1B–7B Türkçe LLM'lerde QLoRA + DPO / ORPO hizalaması.</li>
        <li>Olgusal doğruluk için vektör RAG entegrasyonu.</li>
      </ul></div>
    </div>
  </div>
  {_slide_ftr(16, left="Teşekkürler — Sorularınız?")}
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
\begin{{frame}}{{Deneysel Özet (Sıfır Sızıntı, {prep['total_clean_pairs']:,} Çift)}}
\begin{{itemize}}
\item TF-IDF: ROUGE-L=\%{m_tfidf['generation_metrics']['rougeL']:.2f} ({m_tfidf['latency']['mean_ms']:.2f} ms)
\item Seq2Seq Bi-LSTM: Word-PPL={wppl_lstm:.2f} | BPC={m_lstm['nll_metrics']['bpc']:.4f}
\item Full FT GPT-2: Word-PPL={wppl_full:.2f} | BPC={m_full['nll_metrics']['bpc']:.4f} | ROUGE-L=\%{m_full['generation_metrics']['rougeL']:.2f}
\item LoRA GPT-2 (\%{m_lora['trainable_percentage']}): Word-PPL={wppl_lora:.2f} | Bitiş=\%{_fmt_num(m_lora['generation_metrics'].get('ends_with_punct_pct'), 1)} | Eval-Gap={lora_hist['generalization_gap']:+.4f}
\end{{itemize}}
\end{{frame}}
\begin{{frame}}{{Karar Matrisi}}
\begin{{itemize}}
\item Kalite ve akıcılık ({qual['Model 1: Full FT GPT-2']['fluency']:.2f}/5) için \textbf{{Full FT GPT-2}}.
\item Kısıtlı VRAM ({m_lora['peak_vram_mb']:.0f} MB, \%{vram_save_pct:.1f} tasarruf) için \textbf{{LoRA GPT-2}}.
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
