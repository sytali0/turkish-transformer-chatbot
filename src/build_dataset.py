"""
Hugging Face üzerinden 7 farklı Türkçe diyalog/sohbet kaynağını indirip birleştiren ham veri derleyici.
Not: Bu betik yalnızca ham veri sıfırdan yeniden derlenmek istendiğinde çalıştırılır;
temizlenmiş 50.000 diyalogluk Train/Val/Test ayrımı `data/` klasöründe hazırdır.
"""

from __future__ import annotations

import os
import re
import unicodedata

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

from src.utils import configure_utf8_stdio


def clean_raw_line(text: str) -> str:
    """Kod bloklarını temizler, Unicode NFC uygular ve boşlukları normalize eder."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_raw_pair(inp: str, tgt: str) -> bool:
    """Temel uzunluk ve papağan yanıt denetimini yapar."""
    if not inp or not tgt or inp.lower() == tgt.lower():
        return False
    return (2 <= len(inp.split()) <= 50) and (2 <= len(tgt.split()) <= 75)


def collect_100k_hf_dialogues(
    target_count: int = 100000,
    output_csv: str = "data/turkish_dialogues_100k.csv",
) -> pd.DataFrame:
    """7 açık kaynaklı Hugging Face Türkçe diyalog veri kümesinden ham çiftleri derler."""
    configure_utf8_stdio()
    collected: list[dict] = []
    seen: set[tuple[str, str]] = set()
    stats: dict[str, int] = {}

    def add_pair(inp: str, tgt: str, src: str) -> bool:
        if len(collected) >= target_count:
            return False
        inp_c = clean_raw_line(inp)
        tgt_c = clean_raw_line(tgt)
        if not is_valid_raw_pair(inp_c, tgt_c):
            return False
        key = (inp_c.lower(), tgt_c.lower())
        if key in seen:
            return False
        seen.add(key)
        collected.append({"kullanici_girdisi": inp_c, "yanit": tgt_c, "kaynak": src})
        stats[src] = stats.get(src, 0) + 1
        return True

    pair_sources = [
        ("odmow/turkish-dialogues", "train", "odmow_turkish_dialogues"),
        ("sixfingerdev/chatbot-turkish-dataset-sixfinger-2b", "train", "sixfinger_chatbot"),
    ]
    for hf_id, split_name, key_name in pair_sources:
        ds = load_dataset(hf_id, split=split_name)
        for item in ds:
            add_pair(item.get("input", ""), item.get("output", ""), key_name)

    chat_sources = [
        ("3nesdeniz/turkish-daily-dialogues-5k", ["train", "validation", "test"], "3nesdeniz_daily_dialogues"),
        ("emreseyhan/Turkish-customer-service-conversations", ["train"], "customer_service_dialogues"),
        ("kilicai/turkish-sft-multi-turn-dialogue-10k", ["train"], "kilicai_multi_turn_dialogue"),
        ("cisimcik/turkish-chat-max-25k", ["train"], "cisimcik_turkish_chat"),
        ("Ba2han/Turkish_Chat-1402", ["train"], "ba2han_turkish_chat"),
    ]
    for hf_id, splits, key_name in chat_sources:
        if len(collected) >= target_count:
            break
        for sp in splits:
            ds = load_dataset(hf_id, split=sp)
            for item in tqdm(ds, desc=key_name, leave=False):
                msgs = item.get("messages", [])
                for i in range(len(msgs) - 1):
                    if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                        add_pair(msgs[i].get("content", ""), msgs[i + 1].get("content", ""), key_name)
                        if len(collected) >= target_count:
                            break
                if len(collected) >= target_count:
                    break

    df = pd.DataFrame(collected)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Derlenen ham diyalog sayısı: {len(df):,} -> {output_csv}")
    return df


if __name__ == "__main__":
    collect_100k_hf_dialogues()
