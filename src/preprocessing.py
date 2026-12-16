"""
Veri Ön İşleme, Unicode NFC Normalizasyonu, Temizleme, Stratified Bölümleme (%80/%10/%10)
ve Tokenizasyon / Kesilme (Truncation) / OOV İstatistik Hesaplama Modülü.
"""

from __future__ import annotations

import html
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from src.utils import (
    DEFAULT_SEED,
    PROMPT_TEMPLATE,
    SOURCE_METADATA,
    configure_utf8_stdio,
    set_seed,
    tokenize_turkish_words,
)


def clean_dialogue_text(text: str) -> str:
    """Metne Unicode NFC normalizasyonu uygular; HTML, kontrol karakteri ve markdown kalıntılarını temizler."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\ufffd", "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"[-—_]{2,}\s*$", "", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return unicodedata.normalize("NFC", text)


def is_natural_dialogue(inp: str, tgt: str) -> bool:
    """Doğal Türkçe diyalog uzunluğu ve anlamlılık denetimi yapar."""
    if not inp or not tgt or inp.lower() == tgt.lower():
        return False
    w_inp = inp.split()
    w_tgt = tgt.split()
    if not (2 <= len(w_inp) <= 35) or not (2 <= len(w_tgt) <= 45):
        return False
    if sum(1 for c in inp if c.isalpha()) < 3 or sum(1 for c in tgt if c.isalpha()) < 3:
        return False
    return True


def _length_stats(series: pd.Series) -> dict:
    arr = np.array(series.tolist(), dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "median": int(np.median(arr)),
        "std": round(float(arr.std()), 2),
        "p95": int(np.percentile(arr, 95)),
        "min": int(arr.min()),
        "max": int(arr.max()),
    }


def preprocess_and_split(
    raw_csv: str = "data/turkish_dialogues_100k.csv",
    output_dir: str = "data",
    target_size: int = 50000,
    seed: int = DEFAULT_SEED,
) -> dict:
    """100k ham veriyi temizler, 50.000 doğal diyalog seçer ve stratified %80/%10/%10 böler."""
    configure_utf8_stdio()
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    df_raw = pd.read_csv(raw_csv)
    raw_count = len(df_raw)

    df_raw["girdi"] = df_raw["kullanici_girdisi"].astype(str).apply(clean_dialogue_text)
    df_raw["yanit"] = df_raw["yanit"].astype(str).apply(clean_dialogue_text)
    df_raw["kaynak"] = df_raw["kaynak"].astype(str).str.strip()

    mask = [is_natural_dialogue(g, y) for g, y in zip(df_raw["girdi"], df_raw["yanit"])]
    df_filtered = df_raw[mask].drop_duplicates(subset=["girdi", "yanit"]).reset_index(drop=True)
    filtered_count = len(df_filtered)

    priority_sources = [
        "odmow_turkish_dialogues",
        "3nesdeniz_daily_dialogues",
        "customer_service_dialogues",
        "cisimcik_turkish_chat",
        "kilicai_multi_turn_dialogue",
        "sixfinger_chatbot",
    ]
    df_p1 = df_filtered[df_filtered["kaynak"].isin(priority_sources)]
    df_p2 = df_filtered[~df_filtered["kaynak"].isin(priority_sources)]

    remaining = max(0, target_size - len(df_p1))
    if remaining > 0 and len(df_p2) >= remaining:
        df_50k = pd.concat([df_p1, df_p2.sample(n=remaining, random_state=seed)], ignore_index=True)
    else:
        df_50k = df_filtered.sample(n=min(target_size, len(df_filtered)), random_state=seed)

    df_50k = df_50k[["girdi", "yanit", "kaynak"]].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Stratified split: 80% Train, 10% Validation, 10% Test
    train_df, temp_df = train_test_split(
        df_50k, test_size=0.20, random_state=seed, stratify=df_50k["kaynak"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["kaynak"]
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False, encoding="utf-8-sig")
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False, encoding="utf-8-sig")
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False, encoding="utf-8-sig")

    summary = compute_dataset_statistics(
        data_dir=output_dir,
        raw_count=raw_count,
        filtered_count=filtered_count,
        seed=seed,
    )
    print(f"Ön işleme tamamlandı: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}")
    return summary


def compute_dataset_statistics(
    data_dir: str = "data",
    bpe_path: str = "tokenizer/turkish_bpe_12k.json",
    gpt2_name: str = "redrussianarmy/gpt2-turkish-cased",
    bilstm_max_len: int = 48,
    gpt2_max_len: int = 112,
    raw_count: int | None = None,
    filtered_count: int | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bölünmüş veri kümeleri üzerinde kelime, BPE token, kesilme ve OOV istatistiklerini hesaplar."""
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Önceki özetteki ham sayıları koru (eğer raw_csv temizlendiyse)
    summary_path = os.path.join(data_dir, "preprocessing_summary.json")
    if (raw_count is None or filtered_count is None) and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        raw_count = raw_count or prev.get("raw_pairs_before_cleaning")
        filtered_count = filtered_count or prev.get("pairs_after_length_and_dedup_filter")

    inp_word_lens = all_df["girdi"].astype(str).apply(lambda x: len(x.split()))
    tgt_word_lens = all_df["yanit"].astype(str).apply(lambda x: len(x.split()))

    source_counts = all_df["kaynak"].value_counts().to_dict()
    source_details = []
    for src_key, cnt in source_counts.items():
        meta = SOURCE_METADATA.get(src_key, {"hf_id": src_key, "label": src_key, "domain": "Genel", "url": ""})
        source_details.append({
            "key": src_key,
            "hf_id": meta["hf_id"],
            "label": meta["label"],
            "domain": meta["domain"],
            "url": meta["url"],
            "count": int(cnt),
            "percentage": round(cnt / len(all_df) * 100.0, 2),
        })

    # Kelime düzeyinde OOV analizi (Train vs Val/Test)
    train_words = set()
    for col in ("girdi", "yanit"):
        for txt in train_df[col].astype(str):
            train_words.update(tokenize_turkish_words(txt))

    def _oov_rate(df_part: pd.DataFrame) -> float:
        total_w = 0
        oov_w = 0
        for col in ("girdi", "yanit"):
            for txt in df_part[col].astype(str):
                ws = tokenize_turkish_words(txt)
                total_w += len(ws)
                oov_w += sum(1 for w in ws if w not in train_words)
        return round((oov_w / max(1, total_w)) * 100.0, 2)

    tokenizer_stats = {}
    if os.path.exists(bpe_path):
        bpe_tok = Tokenizer.from_file(bpe_path)
        enc_lens = [len(bpe_tok.encode(str(g)).ids) + 2 for g in all_df["girdi"]]
        dec_lens = [len(bpe_tok.encode(str(y)).ids) + 1 for y in all_df["yanit"]]
        trunc_enc = sum(1 for l in enc_lens if l > bilstm_max_len) / len(enc_lens) * 100.0
        trunc_dec = sum(1 for l in dec_lens if l > bilstm_max_len) / len(dec_lens) * 100.0
        tokenizer_stats["bpe_12k"] = {
            "vocab_size": bpe_tok.get_vocab_size(),
            "max_len": bilstm_max_len,
            "input_token_stats": _length_stats(pd.Series(enc_lens)),
            "target_token_stats": _length_stats(pd.Series(dec_lens)),
            "input_truncation_rate_pct": round(trunc_enc, 2),
            "target_truncation_rate_pct": round(trunc_dec, 2),
            "oov_rate_pct": 0.0,
        }

    try:
        gpt2_tok = AutoTokenizer.from_pretrained(gpt2_name)
        full_lens = []
        for g, y in zip(all_df["girdi"].astype(str), all_df["yanit"].astype(str)):
            full_str = PROMPT_TEMPLATE.format(girdi=g.strip()) + y.strip() + (gpt2_tok.eos_token or "")
            full_lens.append(len(gpt2_tok.encode(full_str, add_special_tokens=False)))
        trunc_gpt2 = sum(1 for l in full_lens if l > gpt2_max_len) / len(full_lens) * 100.0
        tokenizer_stats["gpt2_turkish"] = {
            "model_name": gpt2_name,
            "vocab_size": len(gpt2_tok),
            "max_len": gpt2_max_len,
            "full_sequence_token_stats": _length_stats(pd.Series(full_lens)),
            "truncation_rate_pct": round(trunc_gpt2, 2),
        }
    except Exception as e:
        tokenizer_stats["gpt2_turkish_error"] = str(e)

    summary = {
        "project": "Önceden Eğitilmiş Türkçe Modellerle İnce Ayar (Fine-Tuning) Tabanlı Chatbot Geliştirme ve Seq2Seq Karşılaştırmalı Başarım Analizi",
        "student": "Seyit Ali Arslan (240711024)",
        "university": "Atatürk Üniversitesi, Yapay Zeka ve Veri Mühendisliği",
        "seed": seed,
        "raw_pairs_before_cleaning": raw_count,
        "pairs_after_length_and_dedup_filter": filtered_count,
        "total_clean_pairs": int(len(all_df)),
        "splits": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "split_ratios": {"train": 0.80, "validation": 0.10, "test": 0.10},
        "input_word_stats": _length_stats(inp_word_lens),
        "target_word_stats": _length_stats(tgt_word_lens),
        "avg_input_words": round(float(inp_word_lens.mean()), 2),
        "avg_target_words": round(float(tgt_word_lens.mean()), 2),
        "median_input_words": int(inp_word_lens.median()),
        "median_target_words": int(tgt_word_lens.median()),
        "word_level_train_vocab_size": len(train_words),
        "word_level_val_oov_rate_pct": _oov_rate(val_df),
        "word_level_test_oov_rate_pct": _oov_rate(test_df),
        "source_distribution": source_counts,
        "source_details": source_details,
        "tokenizer_stats": tokenizer_stats,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    if os.path.exists("data/turkish_dialogues_100k.csv"):
        preprocess_and_split()
    else:
        compute_dataset_statistics()
