"""
Hata Analizi ve Şeffaf Niteliksel Değerlendirme Modülü.
`results/test_predictions.csv` (500 gerçek test tahmini) üzerinde:
  1. Girdi uzunluğu gruplarına (Kısa / Orta / Uzun) göre performans kırılımı
  2. Veri kaynağı / alan (domain) bazında performans kırılımı
  3. Tekrar döngüsü, düzgün noktalama bitişi, aşırı kısa yanıt ve uzunluk oranı hata istatistikleri
  4. Gerçek 5 Başarılı + 5 Başarısız test örneği seçimi ve kök-neden sınıflandırması
  5. Denetlenebilir 30 diyalogluk nitel değerlendirme tablosunun özeti
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from src.evaluate import select_stratified_subset
from src.utils import (
    DEFAULT_SEED,
    SOURCE_METADATA,
    compute_generation_metrics,
    configure_utf8_stdio,
    ends_with_punctuation,
    has_repeated_bigram,
)

MODEL_KEYS = ["tfidf", "bilstm", "gpt2_zeroshot", "gpt2_full", "gpt2_lora"]
MODEL_LABELS = {
    "tfidf": "TF-IDF Retrieval",
    "bilstm": "Seq2Seq Bi-LSTM",
    "gpt2_zeroshot": "Zero-Shot GPT-2",
    "gpt2_full": "Full FT GPT-2",
    "gpt2_lora": "LoRA GPT-2",
}


def _length_bucket(n_words: int) -> str:
    if n_words <= 8:
        return "Kısa (2-8 kelime)"
    if n_words <= 16:
        return "Orta (9-16 kelime)"
    return "Uzun (17+ kelime)"


def compute_quantitative_error_breakdown(preds: pd.DataFrame) -> dict:
    """Uzunluk, alan (source) ve hata türü bazında nicel kırılımları hesaplar."""
    preds = preds.copy()
    preds["length_bucket"] = preds["input_words"].apply(_length_bucket)

    by_length = {}
    for bucket in ["Kısa (2-8 kelime)", "Orta (9-16 kelime)", "Uzun (17+ kelime)"]:
        sub = preds[preds["length_bucket"] == bucket]
        if sub.empty:
            continue
        refs = sub["yanit"].astype(str).tolist()
        bucket_stats = {"count": int(len(sub)), "models": {}}
        for mk in MODEL_KEYS:
            hyps = sub[f"{mk}_reply"].fillna("").astype(str).tolist()
            gm = compute_generation_metrics(refs, hyps)
            entry = {
                "rougeL": gm["rougeL"],
                "token_f1": gm["token_f1"],
                "distinct2": gm["distinct2"],
                "bigram_repeat_rate_pct": gm["bigram_repeat_rate_pct"],
                "ends_with_punct_pct": gm["ends_with_punct_pct"],
            }
            if f"{mk}_bertscore_f1" in sub.columns:
                entry["bertscore_f1"] = round(float(sub[f"{mk}_bertscore_f1"].astype(float).mean()), 2)
            bucket_stats["models"][mk] = entry
        by_length[bucket] = bucket_stats

    by_source = {}
    for src_key, sub in preds.groupby("kaynak"):
        refs = sub["yanit"].astype(str).tolist()
        meta = SOURCE_METADATA.get(src_key, {"label": src_key, "domain": src_key})
        src_stats = {"label": meta["label"], "domain": meta["domain"], "count": int(len(sub)), "models": {}}
        for mk in MODEL_KEYS:
            hyps = sub[f"{mk}_reply"].fillna("").astype(str).tolist()
            gm = compute_generation_metrics(refs, hyps)
            entry = {
                "rougeL": gm["rougeL"],
                "token_f1": gm["token_f1"],
                "distinct2": gm["distinct2"],
                "ends_with_punct_pct": gm["ends_with_punct_pct"],
            }
            if f"{mk}_bertscore_f1" in sub.columns:
                entry["bertscore_f1"] = round(float(sub[f"{mk}_bertscore_f1"].astype(float).mean()), 2)
            src_stats["models"][mk] = entry
        by_source[src_key] = src_stats

    error_taxonomy = {}
    for mk in MODEL_KEYS:
        hyps = preds[f"{mk}_reply"].fillna("").astype(str).tolist()
        word_lens = [len(h.split()) for h in hyps]
        ref_mean = float(preds["target_words"].mean())
        repeat_cnt = sum(1 for h in hyps if has_repeated_bigram(h))
        punct_cnt = sum(1 for h in hyps if ends_with_punctuation(h))
        short_cnt = sum(1 for wl in word_lens if wl < 4)
        zero_rl = sum(1 for v in preds[f"{mk}_rougeL"] if float(v) == 0.0)
        n = len(preds)
        error_taxonomy[mk] = {
            "display_name": MODEL_LABELS[mk],
            "bigram_repeat_rate_pct": round(repeat_cnt / n * 100.0, 2),
            "ends_with_punct_pct": round(punct_cnt / n * 100.0, 2),
            "too_short_lt4_words_pct": round(short_cnt / n * 100.0, 2),
            "zero_rougeL_rate_pct": round(zero_rl / n * 100.0, 2),
            "avg_length_ratio_vs_ref": round((sum(word_lens) / n) / max(1e-6, ref_mean), 2),
        }

    return {
        "total_test_samples": int(len(preds)),
        "by_input_length": by_length,
        "by_source": by_source,
        "error_taxonomy": error_taxonomy,
    }


def export_audit_candidates(
    preds_csv: str = "results/test_predictions.csv",
    seed: int = DEFAULT_SEED,
    overwrite_qual: bool = False,
) -> dict:
    """Test tahminlerinden kırılımları, aday başarılı/başarısız örnekleri ve 30 niteliksel diyaloğu çıkarır."""
    configure_utf8_stdio()
    preds = pd.read_csv(preds_csv)
    breakdown = compute_quantitative_error_breakdown(preds)

    qual_path = "results/qualitative_evaluation_30.csv"
    if overwrite_qual or not os.path.exists(qual_path):
        sub30 = select_stratified_subset(preds, n=30, seed=seed)
        rows = []
        for idx, r in sub30.iterrows():
            rows.append({
                "eval_id": idx + 1,
                "sample_id": int(r["sample_id"]),
                "kaynak": r["kaynak"],
                "girdi": r["girdi"],
                "gercek_yanit": r["yanit"],
                "bilstm_reply": r["bilstm_reply"],
                "full_ft_reply": r["gpt2_full_reply"],
                "lora_reply": r["gpt2_lora_reply"],
                "bilstm_fluency": "", "bilstm_coherence": "", "bilstm_relevance": "",
                "full_ft_fluency": "", "full_ft_coherence": "", "full_ft_relevance": "",
                "lora_fluency": "", "lora_coherence": "", "lora_relevance": "",
                "auditor_note": "",
            })
        pd.DataFrame(rows).to_csv(qual_path, index=False, encoding="utf-8-sig")

    cols = [
        "sample_id", "kaynak", "girdi", "yanit",
        "bilstm_reply", "gpt2_full_reply", "gpt2_lora_reply",
        "bilstm_rougeL", "gpt2_full_rougeL", "gpt2_lora_rougeL",
    ]
    success_cands = preds.sort_values(by=["gpt2_full_rougeL", "gpt2_lora_rougeL"], ascending=False).head(15)
    fail_cands = preds.sort_values(by=["gpt2_full_rougeL", "bilstm_rougeL"], ascending=True).head(25)

    out_cands = {
        "quantitative_breakdown": breakdown,
        "top_success_candidates": success_cands[cols].to_dict(orient="records"),
        "top_failure_candidates": fail_cands[cols].to_dict(orient="records"),
    }
    with open("results/error_candidates.json", "w", encoding="utf-8") as f:
        json.dump(out_cands, f, ensure_ascii=False, indent=2)
    print("✔ Aday hata analizi dosyaları oluşturuldu: results/error_candidates.json & results/qualitative_evaluation_30.csv")
    return out_cands


def finalize_error_analysis(
    preds_csv: str = "results/test_predictions.csv",
    qual_csv: str = "results/qualitative_evaluation_30.csv",
    cases_json: str = "results/audited_error_cases.json",
) -> dict:
    """Denetlenmiş 30 diyalog puanını ve 5+5 başarılı/başarısız vaka analizini birleştirir."""
    configure_utf8_stdio()
    preds = pd.read_csv(preds_csv)
    breakdown = compute_quantitative_error_breakdown(preds)

    qual_df = pd.read_csv(qual_csv)
    qual_summary = {"num_evaluated_dialogues": int(len(qual_df)), "scale": "1-5 Likert", "scores": {}}
    for prefix, name in [
        ("bilstm", "DL Baseline: Seq2Seq Bi-LSTM"),
        ("full_ft", "Model 1: Full FT GPT-2"),
        ("lora", "Model 2: LoRA GPT-2"),
    ]:
        fl = float(qual_df[f"{prefix}_fluency"].astype(float).mean())
        co = float(qual_df[f"{prefix}_coherence"].astype(float).mean())
        re_ = float(qual_df[f"{prefix}_relevance"].astype(float).mean())
        ov = (fl + co + re_) / 3.0
        qual_summary["scores"][name] = {
            "fluency": round(fl, 2),
            "coherence": round(co, 2),
            "relevance": round(re_, 2),
            "overall": round(ov, 2),
        }

    with open(cases_json, "r", encoding="utf-8") as f:
        audited_cases = json.load(f)

    summary = {
        **breakdown,
        "qualitative_evaluation": qual_summary,
        "five_successful_examples": audited_cases["successful_examples"],
        "five_failed_examples": audited_cases["failed_examples"],
    }
    with open("results/error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("✔ Hata analizi özeti kaydedildi: results/error_analysis_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Hata analizi dışa aktarma ve kesinleştirme.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-only", action="store_true", help="Taze aday ve 30 diyalog şablonu üret.")
    group.add_argument("--finalize", action="store_true", help="Denetlenmiş puanları ve vakaları birleştir.")
    args = parser.parse_args()

    if args.export_only:
        export_audit_candidates(overwrite_qual=True)
    elif args.finalize:
        finalize_error_analysis()
    elif os.path.exists("results/audited_error_cases.json") and os.path.exists("results/qualitative_evaluation_30.csv"):
        finalize_error_analysis()
    else:
        export_audit_candidates()


if __name__ == "__main__":
    main()
