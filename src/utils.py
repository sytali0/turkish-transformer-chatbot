"""
Ortak yardımcı fonksiyonlar: tohum sabitleme, ortam bilgisi, Türkçe metrikler ve dil-bağımsız PPL/BPC hesabı.
"""

from __future__ import annotations

import math
import os
import platform
import random
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

DEFAULT_SEED = 42
PROMPT_TEMPLATE = "Kullanıcı: {girdi}\nAsistan: "

SOURCE_METADATA = {
    "ba2han_turkish_chat": {
        "hf_id": "Ba2han/Turkish_Chat-1402",
        "label": "Ba2han / Turkish_Chat-1402",
        "domain": "Genel Bilgi / Karma SFT",
        "url": "https://huggingface.co/datasets/Ba2han/Turkish_Chat-1402",
    },
    "cisimcik_turkish_chat": {
        "hf_id": "cisimcik/turkish-chat-max-25k",
        "label": "cisimcik / turkish-chat-max-25k",
        "domain": "Genel Sohbet",
        "url": "https://huggingface.co/datasets/cisimcik/turkish-chat-max-25k",
    },
    "customer_service_dialogues": {
        "hf_id": "emreseyhan/Turkish-customer-service-conversations",
        "label": "emreseyhan / Customer-Service",
        "domain": "Müşteri Hizmetleri",
        "url": "https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations",
    },
    "3nesdeniz_daily_dialogues": {
        "hf_id": "3nesdeniz/turkish-daily-dialogues-5k",
        "label": "3nesdeniz / Daily-Dialogues-5k",
        "domain": "Günlük Yaşam Diyaloğu",
        "url": "https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k",
    },
    "odmow_turkish_dialogues": {
        "hf_id": "odmow/turkish-dialogues",
        "label": "odmow / turkish-dialogues",
        "domain": "Günlük Konuşma",
        "url": "https://huggingface.co/datasets/odmow/turkish-dialogues",
    },
    "kilicai_multi_turn_dialogue": {
        "hf_id": "kilicai/turkish-sft-multi-turn-dialogue-10k",
        "label": "kilicai / Multi-Turn-SFT-10k",
        "domain": "Çok Turlu Soru-Cevap",
        "url": "https://huggingface.co/datasets/kilicai/turkish-sft-multi-turn-dialogue-10k",
    },
    "sixfinger_chatbot": {
        "hf_id": "sixfingerdev/chatbot-turkish-dataset-sixfinger-2b",
        "label": "sixfingerdev / Chatbot-TR",
        "domain": "Genel Chatbot SFT",
        "url": "https://huggingface.co/datasets/sixfingerdev/chatbot-turkish-dataset-sixfinger-2b",
    },
}

TURKISH_WORD_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşüÂÎÛâîû]+", re.UNICODE)


def configure_utf8_stdio() -> None:
    """Windows konsolunda Türkçe karakterlerin bozulmamasını sağlar."""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Tüm rastgelelik kaynaklarını sabitler (tekrarlanabilirlik)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_env_info(seed: int = DEFAULT_SEED) -> dict:
    """Deney ortamının donanım ve yazılım sürüm bilgisini döndürür."""
    import matplotlib
    import nltk
    import pandas
    import peft
    import sklearn
    import tokenizers
    import transformers

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "tokenizers_version": tokenizers.__version__,
        "scikit_learn_version": sklearn.__version__,
        "nltk_version": nltk.__version__,
        "pandas_version": pandas.__version__,
        "matplotlib_version": matplotlib.__version__,
        "seed": seed,
    }


def turkish_lower(text: str) -> str:
    """Türkçe I/İ kurallarına uygun küçük harf ve NFC normalizasyonu uygular."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("İ", "i").replace("I", "ı")
    return unicodedata.normalize("NFC", text.lower())


def tokenize_turkish_words(text: str) -> list[str]:
    """Türkçe karakterleri koruyarak metni kelime listesine ayırır."""
    return TURKISH_WORD_RE.findall(turkish_lower(text))


class TurkishRougeTokenizer:
    """rouge-score paketi için Türkçe alfabeyi koruyan özel tokenizer."""

    def tokenize(self, text: str) -> list[str]:
        return tokenize_turkish_words(text)


_ROUGE_SCORER = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=False,
    tokenizer=TurkishRougeTokenizer(),
)
_SMOOTH = SmoothingFunction().method1


def compute_per_sample_rouge_l(reference: str, hypothesis: str) -> float:
    """Tek bir örnek için ROUGE-L F1 skorunu (0-100) döndürür."""
    ref_toks = tokenize_turkish_words(reference)
    hyp_toks = tokenize_turkish_words(hypothesis)
    if not ref_toks or not hyp_toks:
        return 0.0
    scores = _ROUGE_SCORER.score(" ".join(ref_toks), " ".join(hyp_toks))
    return round(scores["rougeL"].fmeasure * 100.0, 2)


def compute_per_sample_token_f1(reference: str, hypothesis: str) -> float:
    """Tek bir örnek için kelime örtüşmesi F1 skorunu (0-100) döndürür."""
    ref_toks = tokenize_turkish_words(reference)
    hyp_toks = tokenize_turkish_words(hypothesis)
    if not ref_toks or not hyp_toks:
        return 0.0
    common = Counter(ref_toks) & Counter(hyp_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(hyp_toks)
    rec = num_same / len(ref_toks)
    return round((2.0 * prec * rec / (prec + rec)) * 100.0, 2)


def has_repeated_bigram(text: str) -> bool:
    """Yanıt içinde aynı ikili kelime grubunun tekrar edip etmediğini denetler."""
    toks = tokenize_turkish_words(text)
    if len(toks) < 4:
        return False
    bigrams = list(zip(toks, toks[1:]))
    counts = Counter(bigrams)
    return any(v >= 2 for v in counts.values())


def compute_generation_metrics(references: Iterable[str], hypotheses: Iterable[str]) -> dict:
    """Standart Corpus BLEU-1/2, Türkçe ROUGE-1/2/L, Token F1, Distinct-1/2 ve tekrar oranını hesaplar."""
    refs = list(references)
    hyps = list(hypotheses)
    if not refs or len(refs) != len(hyps):
        raise ValueError("Referans ve tahmin listeleri boş olmamalı ve eşit uzunlukta olmalıdır.")

    corpus_refs: list[list[list[str]]] = []
    corpus_hyps: list[list[str]] = []
    r1_list, r2_list, rl_list, f1_list = [], [], [], []
    all_unigrams: list[str] = []
    all_bigrams: list[tuple[str, str]] = []
    rep_hits = 0
    gen_word_lens = []
    ref_word_lens = []

    for ref, hyp in zip(refs, hyps):
        ref_toks = tokenize_turkish_words(ref)
        hyp_toks = tokenize_turkish_words(hyp)
        ref_word_lens.append(len(ref_toks))
        gen_word_lens.append(len(hyp_toks))

        corpus_refs.append([ref_toks if ref_toks else ["<bos>"]])
        corpus_hyps.append(hyp_toks if hyp_toks else [])

        if not ref_toks or not hyp_toks:
            r1_list.append(0.0)
            r2_list.append(0.0)
            rl_list.append(0.0)
            f1_list.append(0.0)
            continue

        sc = _ROUGE_SCORER.score(" ".join(ref_toks), " ".join(hyp_toks))
        r1_list.append(sc["rouge1"].fmeasure * 100.0)
        r2_list.append(sc["rouge2"].fmeasure * 100.0)
        rl_list.append(sc["rougeL"].fmeasure * 100.0)
        f1_list.append(compute_per_sample_token_f1(ref, hyp))

        all_unigrams.extend(hyp_toks)
        if len(hyp_toks) >= 2:
            bgs = list(zip(hyp_toks, hyp_toks[1:]))
            all_bigrams.extend(bgs)
            if any(v >= 2 for v in Counter(bgs).values()):
                rep_hits += 1

    bleu1 = corpus_bleu(
        corpus_refs, corpus_hyps, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=_SMOOTH
    ) * 100.0
    bleu2 = corpus_bleu(
        corpus_refs, corpus_hyps, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=_SMOOTH
    ) * 100.0

    distinct1 = (len(set(all_unigrams)) / max(1, len(all_unigrams))) * 100.0
    distinct2 = (len(set(all_bigrams)) / max(1, len(all_bigrams))) * 100.0

    n = len(refs)
    return {
        "num_samples": n,
        "bleu1": round(bleu1, 2),
        "bleu2": round(bleu2, 2),
        "rouge1": round(sum(r1_list) / n, 2),
        "rouge2": round(sum(r2_list) / n, 2),
        "rougeL": round(sum(rl_list) / n, 2),
        "token_f1": round(sum(f1_list) / n, 2),
        "distinct1": round(distinct1, 2),
        "distinct2": round(distinct2, 2),
        "bigram_repeat_rate_pct": round((rep_hits / n) * 100.0, 2),
        "avg_gen_words": round(sum(gen_word_lens) / n, 2),
        "avg_ref_words": round(sum(ref_word_lens) / n, 2),
    }


def compute_nll_metrics(total_nll: float, total_tokens: int, total_words: int, total_chars: int) -> dict:
    """Toplam NLL üzerinden token-bazlı ve tokenizer-bağımsız Word-PPL / BPC metriklerini hesaplar."""
    avg_token_loss = total_nll / max(1, total_tokens)
    token_ppl = math.exp(min(avg_token_loss, 20.0))
    avg_word_nll = total_nll / max(1, total_words)
    word_ppl = math.exp(min(avg_word_nll, 20.0))
    bpc = (total_nll / math.log(2.0)) / max(1, total_chars)
    return {
        "loss": round(avg_token_loss, 4),
        "token_ppl": round(token_ppl, 2),
        "word_ppl": round(word_ppl, 2),
        "bpc": round(bpc, 4),
        "evaluated_tokens": int(total_tokens),
        "evaluated_words": int(total_words),
        "evaluated_chars": int(total_chars),
    }
