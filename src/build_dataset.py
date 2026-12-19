"""
Hugging Face üzerinden 7 farklı Türkçe diyalog/sohbet kaynağını indirip birleştiren ham veri derleyici.

Düzeltmeler (v2):
  - Her satıra `conv_id`, `orig_split` ve `turn_index` eklenir (sızıntısız grup bölme için).
  - Çok turlu veri setlerinde öncelikle bağlamı tam açılış turları (`i == 0`) toplanır;
    sonraki turlar yalnızca anaforik (önceki tura bağımlı) başlangıç taşımadığında alınır.
  - `3nesdeniz/turkish-daily-dialogues-5k` için orijinal HF `train`/`validation`/`test` ayrımı korunur.
  - Kod bloğu (```), ağır LaTeX ($$, \\frac, \\text{...}), yarım kalan `:` hedefleri ve
    İngilizce girdi/çıktılar temizleme öncesi doğrudan elenir.
"""

from __future__ import annotations

import os
import re
import unicodedata

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

from src.utils import (
    configure_utf8_stdio,
    has_code_or_latex,
    is_anaphoric_start,
    is_likely_english,
    normalize_match_key,
)


def clean_raw_line(text: str) -> str:
    """Unicode NFC uygular, markdown bağlantılarını sadeleştirir ve boşlukları normalize eder."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_raw_pair(raw_inp: str, raw_tgt: str, clean_inp: str, clean_tgt: str, turn_index: int = 0) -> bool:
    """Temel uzunluk, kod/LaTeX, İngilizce, bağlam bağımlılığı ve papağan yanıt denetimi."""
    if has_code_or_latex(raw_inp) or has_code_or_latex(raw_tgt):
        return False
    if not clean_inp or not clean_tgt:
        return False
    if clean_inp.lower() == clean_tgt.lower():
        return False
    if clean_tgt.strip().endswith(":"):
        return False
    if not (2 <= len(clean_inp.split()) <= 45) or not (2 <= len(clean_tgt.split()) <= 70):
        return False
    if is_likely_english(clean_inp) or is_likely_english(clean_tgt):
        return False
    if turn_index > 0 and is_anaphoric_start(clean_inp):
        return False
    return True


def collect_hf_dialogues(
    target_count: int = 120000,
    output_csv: str = "data/turkish_dialogues_100k.csv",
) -> pd.DataFrame:
    """7 açık kaynaklı Hugging Face Türkçe diyalog veri kümesinden temiz ham çiftleri derler."""
    configure_utf8_stdio()
    collected: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    stats: dict[str, int] = {}
    rejected: dict[str, int] = {"code_latex": 0, "english": 0, "anaphoric": 0, "dangling_colon": 0, "other": 0}

    def add_pair(
        inp: str,
        tgt: str,
        src: str,
        conv_id: str,
        orig_split: str = "",
        turn_index: int = 0,
    ) -> bool:
        if len(collected) >= target_count:
            return False
        raw_i = str(inp or "")
        raw_t = str(tgt or "")
        if has_code_or_latex(raw_i) or has_code_or_latex(raw_t):
            rejected["code_latex"] += 1
            return False
        inp_c = clean_raw_line(raw_i)
        tgt_c = clean_raw_line(raw_t)
        if not inp_c or not tgt_c or inp_c.lower() == tgt_c.lower():
            rejected["other"] += 1
            return False
        if tgt_c.endswith(":"):
            rejected["dangling_colon"] += 1
            return False
        if is_likely_english(inp_c) or is_likely_english(tgt_c):
            rejected["english"] += 1
            return False
        if turn_index > 0 and is_anaphoric_start(inp_c):
            rejected["anaphoric"] += 1
            return False
        if not (2 <= len(inp_c.split()) <= 45) or not (2 <= len(tgt_c.split()) <= 70):
            rejected["other"] += 1
            return False

        key = (normalize_match_key(inp_c), normalize_match_key(tgt_c))
        if not key[0] or not key[1] or key in seen_pairs:
            return False
        seen_pairs.add(key)
        collected.append({
            "kullanici_girdisi": inp_c,
            "yanit": tgt_c,
            "kaynak": src,
            "conv_id": conv_id,
            "orig_split": orig_split,
            "turn_index": turn_index,
        })
        stats[src] = stats.get(src, 0) + 1
        return True

    pair_sources = [
        ("odmow/turkish-dialogues", "train", "odmow_turkish_dialogues"),
        ("sixfingerdev/chatbot-turkish-dataset-sixfinger-2b", "train", "sixfinger_chatbot"),
    ]
    for hf_id, split_name, key_name in pair_sources:
        ds = load_dataset(hf_id, split=split_name)
        for row_idx, item in enumerate(ds):
            add_pair(
                item.get("input", ""),
                item.get("output", ""),
                key_name,
                conv_id=f"{key_name}_{split_name}_{row_idx}",
                orig_split="",
                turn_index=0,
            )

    chat_sources = [
        ("3nesdeniz/turkish-daily-dialogues-5k", ["train", "validation", "test"], "3nesdeniz_daily_dialogues", True),
        ("emreseyhan/Turkish-customer-service-conversations", ["train"], "customer_service_dialogues", False),
        ("kilicai/turkish-sft-multi-turn-dialogue-10k", ["train"], "kilicai_multi_turn_dialogue", False),
        ("cisimcik/turkish-chat-max-25k", ["train"], "cisimcik_turkish_chat", False),
        ("Ba2han/Turkish_Chat-1402", ["train"], "ba2han_turkish_chat", False),
    ]

    # Geçiş 1: Tüm konuşmaların ilk (bağlamı tam) turlarını öncelikli olarak al
    deferred_turns: list[tuple[str, str, str, str, str, int]] = []
    for hf_id, splits, key_name, keep_orig_split in chat_sources:
        if len(collected) >= target_count:
            break
        for sp in splits:
            ds = load_dataset(hf_id, split=sp)
            for row_idx, item in enumerate(tqdm(ds, desc=f"{key_name}:{sp}", leave=False)):
                msgs = item.get("messages", [])
                conv_id = f"{key_name}_{sp}_{row_idx}"
                orig_sp = sp if keep_orig_split else ""
                turn_pairs = []
                for i in range(len(msgs) - 1):
                    if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                        turn_pairs.append((msgs[i].get("content", ""), msgs[i + 1].get("content", "")))
                if not turn_pairs:
                    continue
                add_pair(turn_pairs[0][0], turn_pairs[0][1], key_name, conv_id=conv_id, orig_split=orig_sp, turn_index=0)
                if len(collected) >= target_count:
                    break
                # 3nesdeniz dışındaki çok turlu sohbetlerde bağlamı kopuk olmayan ek turları ikinci geçiş için sakla
                if not keep_orig_split:
                    for t_idx in range(1, len(turn_pairs)):
                        deferred_turns.append(
                            (turn_pairs[t_idx][0], turn_pairs[t_idx][1], key_name, conv_id, orig_sp, t_idx)
                        )
            if len(collected) >= target_count:
                break

    # Geçiş 2: Hedef hacim dolmadıysa anaforik olmayan ek turları ortak conv_id ile ekle
    if len(collected) < target_count:
        for inp, tgt, key_name, conv_id, orig_sp, t_idx in deferred_turns:
            if len(collected) >= target_count:
                break
            add_pair(inp, tgt, key_name, conv_id=conv_id, orig_split=orig_sp, turn_index=t_idx)

    df = pd.DataFrame(collected)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Derlenen ham diyalog sayısı: {len(df):,} -> {output_csv}")
    print(f"Kaynak dağılımı: {stats}")
    print(f"Elenen ham gürültü: {rejected}")
    return df


# Geriye dönük uyumluluk takma adı
collect_100k_hf_dialogues = collect_hf_dialogues


if __name__ == "__main__":
    collect_hf_dialogues()
