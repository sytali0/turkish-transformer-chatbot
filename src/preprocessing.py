"""
Veri Ön İşleme, Unicode NFC Normalizasyonu, Gürültü/Şablon Temizliği,
Grup-Tabanlı Sızıntısız Stratified Bölümleme (%80/%10/%10) ve Tokenizasyon İstatistikleri.

Düzeltmeler (v2):
  - Kod bloğu, ağır LaTeX, yarım kalan `:` hedef ve İngilizce girdi/çıktı filtreleri.
  - Normalize `girdi` bazlı tam tekilleştirme (`kilicai` %36.9 girdi sızıntısını giderir).
  - `3nesdeniz_daily_dialogues` içinde özdeş `yanit` başına maks 1 örnek (şablon sızıntısını %96.9→%0 indirir);
    genel olarak özdeş `yanit` başına maks 2 örnek.
  - Union-Find bağlı bileşen gruplaması (`conv_id`, `norm_girdi`, `norm_yanit`) + orijinal
    split saygısı (`3nesdeniz`) ile kesinlikle sızıntısız bölünme.
  - Bölünme sonrası zorunlu `AssertionError` sızıntı doğrulaması ve `leakage_audit` kaydı.
  - Simetrik düşük kesilme oranı için varsayılan `bilstm_max_len=96`, `gpt2_max_len=128`.
"""

from __future__ import annotations

import html
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from src.utils import (
    DEFAULT_SEED,
    PROMPT_TEMPLATE,
    SOURCE_METADATA,
    configure_utf8_stdio,
    has_code_or_latex,
    is_anaphoric_start,
    is_likely_english,
    normalize_match_key,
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


def is_natural_dialogue(
    inp: str,
    tgt: str,
    raw_inp: str | None = None,
    raw_tgt: str | None = None,
    turn_index: int = 0,
) -> tuple[bool, str]:
    """Doğal Türkçe diyalog uzunluğu ve gürültü denetimi; (geçti_mi, red_nedeni) döndürür."""
    if has_code_or_latex(raw_inp or inp) or has_code_or_latex(raw_tgt or tgt):
        return False, "code_or_latex"
    if not inp or not tgt or inp.lower() == tgt.lower():
        return False, "empty_or_parrot"
    if tgt.strip().endswith(":"):
        return False, "dangling_colon"
    w_inp = inp.split()
    w_tgt = tgt.split()
    if not (2 <= len(w_inp) <= 35) or not (2 <= len(w_tgt) <= 45):
        return False, "length"
    if sum(1 for c in inp if c.isalpha()) < 3 or sum(1 for c in tgt if c.isalpha()) < 3:
        return False, "non_alpha"
    if is_likely_english(inp) or is_likely_english(tgt):
        return False, "english"
    if turn_index > 0 and is_anaphoric_start(inp):
        return False, "anaphoric"
    return True, "ok"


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


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_stratified_split(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(conv_id, norm_girdi, norm_yanit) bağlı bileşenleri üzerinde %80/%10/%10 sızıntısız bölme yapar."""
    work = df.reset_index(drop=True).copy()
    n = len(work)
    if n == 0:
        raise ValueError("Bölünecek veri kümesi boş.")

    if "norm_girdi" not in work.columns:
        work["norm_girdi"] = work["girdi"].astype(str).apply(normalize_match_key)
    if "norm_yanit" not in work.columns:
        work["norm_yanit"] = work["yanit"].astype(str).apply(normalize_match_key)
    if "conv_id" not in work.columns:
        work["conv_id"] = [f"row_{i}" for i in range(n)]
    if "orig_split" not in work.columns:
        work["orig_split"] = ""

    uf = _UnionFind(n)
    key_owner: dict[tuple[str, str], int] = {}
    for i, row in work.iterrows():
        for kind, val in (
            ("conv", str(row["conv_id"]).strip()),
            ("in", str(row["norm_girdi"]).strip()),
            ("out", str(row["norm_yanit"]).strip()),
        ):
            if not val:
                continue
            k = (kind, val)
            if k in key_owner:
                uf.union(i, key_owner[k])
            else:
                key_owner[k] = i

    comp_rows: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_rows[uf.find(i)].append(i)

    # Her bağlı bileşeni baskın kaynak ve (varsa) orijinal split'e bağla
    split_assign: dict[int, str] = {}
    comps_by_source: dict[str, list[list[int]]] = defaultdict(list)
    source_orig_counts: dict[str, Counter] = defaultdict(Counter)

    rng = np.random.default_rng(seed)
    for _, rows in comp_rows.items():
        srcs = Counter(str(work.at[r, "kaynak"]) for r in rows)
        dom_src = srcs.most_common(1)[0][0]
        orig_vals = [str(work.at[r, "orig_split"]).strip().lower() for r in rows]
        orig_vals = [v for v in orig_vals if v in ("train", "validation", "val", "test")]
        if orig_vals:
            norm_orig = ["validation" if v == "val" else v for v in orig_vals]
            # Çakışma halinde train öncelikli çoğunluk oyu
            oc = Counter(norm_orig)
            chosen = max(oc.items(), key=lambda kv: (kv[1], 1 if kv[0] == "train" else 0))[0]
            for r in rows:
                split_assign[r] = chosen
            source_orig_counts[dom_src][chosen] += len(rows)
        else:
            comps_by_source[dom_src].append(rows)

    for src in sorted(comps_by_source.keys()):
        groups = comps_by_source[src]
        order = rng.permutation(len(groups))
        total_src = sum(len(g) for g in groups)
        t_val = max(1 if total_src >= 10 else 0, int(round(total_src * val_ratio)))
        t_test = max(1 if total_src >= 10 else 0, int(round(total_src * test_ratio)))
        c_val = 0
        c_test = 0
        for gi in order:
            g = groups[int(gi)]
            if c_test + len(g) <= t_test or (c_test < t_test and len(g) <= max(1, t_test - c_test + 1)):
                sp = "test"
                c_test += len(g)
            elif c_val + len(g) <= t_val or (c_val < t_val and len(g) <= max(1, t_val - c_val + 1)):
                sp = "validation"
                c_val += len(g)
            else:
                sp = "train"
            for r in g:
                split_assign[r] = sp

    work["_split"] = [split_assign[i] for i in range(n)]
    out_cols = [c for c in ("girdi", "yanit", "kaynak", "conv_id", "orig_split") if c in df.columns or c in ("girdi", "yanit", "kaynak")]
    train_df = work[work["_split"] == "train"][out_cols].reset_index(drop=True)
    val_df = work[work["_split"] == "validation"][out_cols].reset_index(drop=True)
    test_df = work[work["_split"] == "test"][out_cols].reset_index(drop=True)
    return train_df, val_df, test_df


def audit_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    strict: bool = True,
) -> dict:
    """Train/Val/Test arasında tam ve normalize çift/girdi/yanıt çakışmasını denetler."""
    def _sets(d: pd.DataFrame):
        exact_g = set(d["girdi"].astype(str))
        exact_y = set(d["yanit"].astype(str))
        exact_p = set(zip(d["girdi"].astype(str), d["yanit"].astype(str)))
        norm_g = set(d["girdi"].astype(str).apply(normalize_match_key))
        norm_y = set(d["yanit"].astype(str).apply(normalize_match_key))
        return exact_g, exact_y, exact_p, norm_g, norm_y

    tr_g, tr_y, tr_p, tr_ng, tr_ny = _sets(train_df)
    va_g, va_y, va_p, va_ng, va_ny = _sets(val_df)
    te_g, te_y, te_p, te_ng, te_ny = _sets(test_df)

    audit = {
        "exact_pair_overlap": {
            "train_val": len(tr_p & va_p),
            "train_test": len(tr_p & te_p),
            "val_test": len(va_p & te_p),
        },
        "exact_girdi_overlap": {
            "train_val": len(tr_g & va_g),
            "train_test": len(tr_g & te_g),
            "val_test": len(va_g & te_g),
        },
        "exact_yanit_overlap": {
            "train_val": len(tr_y & va_y),
            "train_test": len(tr_y & te_y),
            "val_test": len(va_y & te_y),
        },
        "norm_girdi_overlap": {
            "train_val": len(tr_ng & va_ng),
            "train_test": len(tr_ng & te_ng),
            "val_test": len(va_ng & te_ng),
        },
        "norm_yanit_overlap": {
            "train_val": len(tr_ny & va_ny),
            "train_test": len(tr_ny & te_ny),
            "val_test": len(va_ny & te_ny),
        },
    }
    if strict:
        for k, sub in audit.items():
            total = sum(sub.values())
            assert total == 0, f"Veri sızıntısı tespit edildi! {k}={sub}"
    return audit


def preprocess_and_split(
    raw_csv: str = "data/turkish_dialogues_100k.csv",
    output_dir: str = "data",
    target_size: int = 50000,
    seed: int = DEFAULT_SEED,
    bilstm_max_len: int = 96,
    gpt2_max_len: int = 128,
) -> dict:
    """Ham veriyi temizler, şablon/girdi/yanıt tekilleştirir ve sızıntısız grup-stratifiye böler."""
    configure_utf8_stdio()
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    df_raw = pd.read_csv(raw_csv)
    raw_count = len(df_raw)

    raw_inp_col = df_raw["kullanici_girdisi"].astype(str)
    raw_tgt_col = df_raw["yanit"].astype(str)
    df_raw["girdi"] = raw_inp_col.apply(clean_dialogue_text)
    df_raw["yanit"] = raw_tgt_col.apply(clean_dialogue_text)
    df_raw["kaynak"] = df_raw["kaynak"].astype(str).str.strip()
    if "conv_id" not in df_raw.columns:
        df_raw["conv_id"] = [f"row_{i}" for i in range(raw_count)]
    if "orig_split" not in df_raw.columns:
        df_raw["orig_split"] = ""
    if "turn_index" not in df_raw.columns:
        df_raw["turn_index"] = 0

    filter_counts: Counter = Counter()
    keep_mask = []
    for ri, rt, ci, ct, ti in zip(
        raw_inp_col, raw_tgt_col, df_raw["girdi"], df_raw["yanit"], df_raw["turn_index"].fillna(0).astype(int)
    ):
        ok, reason = is_natural_dialogue(ci, ct, raw_inp=ri, raw_tgt=rt, turn_index=ti)
        keep_mask.append(ok)
        if not ok:
            filter_counts[reason] += 1

    df_filt = df_raw[keep_mask].copy().reset_index(drop=True)
    df_filt["norm_girdi"] = df_filt["girdi"].apply(normalize_match_key)
    df_filt["norm_yanit"] = df_filt["yanit"].apply(normalize_match_key)

    # 1) Tam normalize girdi tekilleştirmesi (kilicai gibi yinelenen soruları temizler)
    before_in_dedup = len(df_filt)
    df_filt = df_filt[df_filt["norm_girdi"].str.len() > 0]
    df_filt = df_filt[df_filt["norm_yanit"].str.len() > 0]
    df_filt = df_filt.drop_duplicates(subset=["norm_girdi"]).reset_index(drop=True)
    filter_counts["dup_norm_girdi"] = before_in_dedup - len(df_filt)

    # 2) Şablon yanıt baskılama: 3nesdeniz için yanıt başına maks 1, genel olarak maks 2
    df_filt = df_filt.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    global_y_cnt: Counter = Counter()
    src_3n_y: set[str] = set()
    kept_indices = []
    template_dropped = 0
    for idx, row in df_filt.iterrows():
        ny = row["norm_yanit"]
        src = row["kaynak"]
        if src == "3nesdeniz_daily_dialogues":
            if ny in src_3n_y:
                template_dropped += 1
                continue
            src_3n_y.add(ny)
        if global_y_cnt[ny] >= 2:
            template_dropped += 1
            continue
        global_y_cnt[ny] += 1
        kept_indices.append(idx)
    df_filt = df_filt.loc[kept_indices].reset_index(drop=True)
    filter_counts["template_or_dup_yanit"] = template_dropped
    filtered_count = len(df_filt)

    # Günlük sohbet ve çok-alanlı kaynaklara öncelik ver
    priority_sources = [
        "odmow_turkish_dialogues",
        "3nesdeniz_daily_dialogues",
        "customer_service_dialogues",
        "cisimcik_turkish_chat",
        "kilicai_multi_turn_dialogue",
        "sixfinger_chatbot",
    ]
    df_p1 = df_filt[df_filt["kaynak"].isin(priority_sources)]
    df_p2 = df_filt[~df_filt["kaynak"].isin(priority_sources)]

    remaining = max(0, target_size - len(df_p1))
    if len(df_filt) <= target_size:
        df_selected = df_filt.copy()
    elif remaining > 0 and len(df_p2) >= remaining:
        df_selected = pd.concat([df_p1, df_p2.sample(n=remaining, random_state=seed)], ignore_index=True)
    else:
        df_selected = df_filt.sample(n=min(target_size, len(df_filt)), random_state=seed)

    df_selected = df_selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_df, val_df, test_df = group_stratified_split(df_selected, seed=seed)
    leakage_audit = audit_split_leakage(train_df, val_df, test_df, strict=True)

    # CSV'lere temiz temel sütunları yaz
    save_cols = ["girdi", "yanit", "kaynak"]
    train_df[save_cols].to_csv(os.path.join(output_dir, "train.csv"), index=False, encoding="utf-8-sig")
    val_df[save_cols].to_csv(os.path.join(output_dir, "val.csv"), index=False, encoding="utf-8-sig")
    test_df[save_cols].to_csv(os.path.join(output_dir, "test.csv"), index=False, encoding="utf-8-sig")

    summary = compute_dataset_statistics(
        data_dir=output_dir,
        bilstm_max_len=bilstm_max_len,
        gpt2_max_len=gpt2_max_len,
        raw_count=raw_count,
        filtered_count=filtered_count,
        filter_audit=dict(filter_counts),
        leakage_audit=leakage_audit,
        seed=seed,
    )
    print(
        f"Ön işleme tamamlandı (0 sızıntı doğrulandı): "
        f"Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}"
    )
    print(f"Elenen gürültü/tekrar istatistikleri: {dict(filter_counts)}")
    return summary


def compute_dataset_statistics(
    data_dir: str = "data",
    bpe_path: str = "tokenizer/turkish_bpe_12k.json",
    gpt2_name: str = "redrussianarmy/gpt2-turkish-cased",
    bilstm_max_len: int = 96,
    gpt2_max_len: int = 128,
    raw_count: int | None = None,
    filtered_count: int | None = None,
    filter_audit: dict | None = None,
    leakage_audit: dict | None = None,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bölünmüş veri kümeleri üzerinde kelime, BPE token, kesilme, OOV ve sızıntı istatistiklerini hesaplar."""
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    summary_path = os.path.join(data_dir, "preprocessing_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        raw_count = raw_count if raw_count is not None else prev.get("raw_pairs_before_cleaning")
        filtered_count = filtered_count if filtered_count is not None else prev.get("pairs_after_length_and_dedup_filter")
        filter_audit = filter_audit if filter_audit is not None else prev.get("filter_audit")

    if leakage_audit is None:
        leakage_audit = audit_split_leakage(train_df, val_df, test_df, strict=False)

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

    n_total = max(1, len(all_df))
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
        "split_ratios": {
            "train": round(len(train_df) / n_total, 4),
            "validation": round(len(val_df) / n_total, 4),
            "test": round(len(test_df) / n_total, 4),
        },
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
        "filter_audit": filter_audit or {},
        "leakage_audit": leakage_audit,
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
