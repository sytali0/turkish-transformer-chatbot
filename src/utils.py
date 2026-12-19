"""
Ortak yardımcı fonksiyonlar: tohum sabitleme, ortam bilgisi, metin filtreleri,
Türkçe metrikler (BLEU, ROUGE, Token-F1, BERTScore, Distinct-n), istatistiksel
anlamlılık (paired bootstrap) ve tokenizer-bağımsız Word-PPL / BPC hesabı.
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
from typing import Iterable, Optional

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
TURKISH_DIACRITICS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
CODE_BLOCK_RE = re.compile(r"```")
HEAVY_LATEX_RE = re.compile(r"\$\$|\\frac|\\text\{|\\times|\\sqrt|\\begin\{|\\end\{")
ANAPHORIC_START_RE = re.compile(
    r"^(tamam|evet|hayır|peki|teşekkür(?:ler| ederim)?|sağol(?:un)?|anladım|"
    r"elinize sağlık|thanks|thank you|ok\b|okay\b|anlıyorum|haklısın(?:ız)?|tabii ki)",
    re.IGNORECASE,
)
ENGLISH_STOPWORDS = frozenset({
    "the", "and", "could", "would", "please", "thanks", "what", "how",
    "with", "from", "this", "that", "should", "your", "have", "are", "you",
    "which", "where", "when", "does", "can", "will", "been", "were", "about",
})
ASCII_EN_WORD_RE = re.compile(r"\b[a-zA-Z]+\b")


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


def get_hardware_info() -> dict:
    """Yalnızca donanım (GPU/VRAM/CUDA) meta bilgisini hızlıca döndürür."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
    }


def get_env_info(seed: int = DEFAULT_SEED) -> dict:
    """Deney ortamının donanım ve yazılım sürüm bilgisini döndürür."""
    import matplotlib
    import nltk
    import pandas
    import peft
    import sklearn
    import tokenizers
    import transformers

    hw = get_hardware_info()
    bert_score_ver = "N/A"
    try:
        import bert_score

        bert_score_ver = getattr(bert_score, "__version__", "installed")
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": hw["cuda_version"],
        "gpu_name": hw["gpu_name"],
        "gpu_vram_gb": hw["gpu_vram_gb"],
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "tokenizers_version": tokenizers.__version__,
        "scikit_learn_version": sklearn.__version__,
        "nltk_version": nltk.__version__,
        "pandas_version": pandas.__version__,
        "matplotlib_version": matplotlib.__version__,
        "bert_score_version": bert_score_ver,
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


def normalize_match_key(text: str) -> str:
    """Tekilleştirme ve sızıntı kontrolü için noktalama/boşluk-bağımsız Türkçe anahtar üretir."""
    return " ".join(tokenize_turkish_words(text))


def has_code_or_latex(text: str) -> bool:
    """Üçlü ters tırnaklı kod bloğu veya ağır LaTeX formül kalıntısı içerip içermediğini kontrol eder."""
    if not isinstance(text, str):
        return False
    return bool(CODE_BLOCK_RE.search(text) or HEAVY_LATEX_RE.search(text))


def is_likely_english(text: str) -> bool:
    """Türkçe özel harf içermeyen ve >= 2 yaygın İngilizce işlev sözcüğü barındıran metni tespit eder."""
    if not isinstance(text, str) or not text.strip():
        return False
    if TURKISH_DIACRITICS_RE.search(text):
        return False
    words = [w.lower() for w in ASCII_EN_WORD_RE.findall(text)]
    if len(words) < 3:
        return False
    en_hits = sum(1 for w in words if w in ENGLISH_STOPWORDS)
    return en_hits >= 2


def is_anaphoric_start(text: str) -> bool:
    """Önceki tura gönderme yapan bağlam-bağımlı sohbet başlangıçlarını tespit eder."""
    if not isinstance(text, str):
        return False
    return bool(ANAPHORIC_START_RE.match(text.strip()))


def ends_with_punctuation(text: str) -> bool:
    """Yanıtın düzgün bir cümle sonu noktalama işareti (. ! ? …) ile bitip bitmediğini kontrol eder."""
    if not isinstance(text, str):
        return False
    stripped = text.strip().rstrip("\"'”’)")
    return bool(stripped) and stripped[-1] in (".", "!", "?", "…")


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
    """Standart Corpus BLEU-1/2, Türkçe ROUGE-1/2/L, Token F1, Distinct-1/2, tekrar ve bitiş oranı."""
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
    punct_hits = 0
    gen_word_lens = []
    ref_word_lens = []

    for ref, hyp in zip(refs, hyps):
        ref_toks = tokenize_turkish_words(ref)
        hyp_toks = tokenize_turkish_words(hyp)
        ref_word_lens.append(len(ref_toks))
        gen_word_lens.append(len(hyp_toks))
        if ends_with_punctuation(hyp):
            punct_hits += 1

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
        "ends_with_punct_pct": round((punct_hits / n) * 100.0, 2),
        "avg_gen_words": round(sum(gen_word_lens) / n, 2),
        "avg_ref_words": round(sum(ref_word_lens) / n, 2),
    }


def compute_bertscore(
    references: Iterable[str],
    hypotheses: Iterable[str],
    model_type: str = "dbmdz/bert-base-turkish-cased",
    device: Optional[str] = None,
    batch_size: int = 32,
) -> Optional[dict]:
    """Anlamsal benzerlik için BERTScore F1 (0-100 ölçeği) hesaplar; paket yoksa None döndürür."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        return None

    refs = [str(r) if str(r).strip() else "." for r in references]
    hyps = [str(h) if str(h).strip() else "." for h in hypotheses]
    if not refs or len(refs) != len(hyps):
        raise ValueError("Referans ve tahmin listeleri boş olmamalı ve eşit uzunlukta olmalıdır.")

    dev = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    _, _, f1 = bert_score_fn(
        hyps,
        refs,
        model_type=model_type,
        num_layers=12,
        verbose=False,
        device=dev,
        batch_size=batch_size,
        rescale_with_baseline=False,
    )
    per_sample = [round(float(v) * 100.0, 2) for v in f1.tolist()]
    return {
        "model_type": model_type,
        "mean_f1": round(float(np.mean(per_sample)), 2),
        "per_sample_f1": per_sample,
    }


def paired_bootstrap_test(
    scores_a: Iterable[float],
    scores_b: Iterable[float],
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> dict:
    """İki modelin örnek bazlı skorları arasında eşleştirilmiş bootstrap anlamlılık testi uygular."""
    a = np.asarray(list(scores_a), dtype=np.float64)
    b = np.asarray(list(scores_b), dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("scores_a ve scores_b eşit uzunlukta ve boş olmamalıdır.")

    diff = a - b
    obs_diff = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diff[idx].mean()

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # İki yönlü p-değeri (sıfır hipotezi: ortalama fark = 0)
    if obs_diff >= 0:
        p_val = 2.0 * float((boot_means <= 0.0).mean())
    else:
        p_val = 2.0 * float((boot_means >= 0.0).mean())
    p_val = min(1.0, max(1.0 / (n_boot + 1), p_val))

    return {
        "mean_a": round(float(a.mean()), 2),
        "mean_b": round(float(b.mean()), 2),
        "mean_diff": round(obs_diff, 2),
        "ci95_low": round(float(ci_low), 2),
        "ci95_high": round(float(ci_high), 2),
        "p_value": round(p_val, 4),
        "significant_p05": bool(p_val < 0.05),
        "n_samples": int(n),
        "n_boot": int(n_boot),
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
