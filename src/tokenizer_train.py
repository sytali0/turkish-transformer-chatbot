"""
Yalnızca Eğitim Kümesi (`data/train.csv`) Üzerinde ByteLevel BPE Tokenizer (12.000 Vocab) Eğitimi.
Doğrulama ve test kümeleri sözlük eğitimine dahil edilmez (sıfır veri sızıntısı).
"""

from __future__ import annotations

import json
import os

import pandas as pd
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from src.utils import DEFAULT_SEED, configure_utf8_stdio, set_seed


def _text_iterator(csv_path: str, chunk_size: int = 5000):
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        texts = []
        for _, row in chunk.iterrows():
            g = str(row.get("girdi", "")).strip()
            y = str(row.get("yanit", "")).strip()
            if g:
                texts.append(g)
            if y:
                texts.append(y)
        yield texts


def train_bpe_tokenizer(
    train_csv: str = "data/train.csv",
    output_dir: str = "tokenizer",
    vocab_size: int = 12000,
    seed: int = DEFAULT_SEED,
) -> Tokenizer:
    """Türkçe sondan eklemeli yapıya uygun 12k ByteLevel BPE tokenizer eğitir."""
    configure_utf8_stdio()
    set_seed(seed)

    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"Eğitim verisi bulunamadı: {train_csv}")

    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "turkish_bpe_12k.json")

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    special_tokens = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]"]
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(_text_iterator(train_csv), trainer=trainer)
    tokenizer.save(model_path)

    config = {
        "project": "Turkish Transformer-Based Chatbot",
        "student": "Seyit Ali Arslan (240711024)",
        "tokenizer_type": "ByteLevel BPE",
        "trained_on": train_csv,
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {tok: tokenizer.token_to_id(tok) for tok in special_tokens},
        "model_file": "tokenizer/turkish_bpe_12k.json",
    }
    with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    test_cases = [
        "Merhaba, nasılsın?",
        "evlerindekilerden",
        "öğrenemeyenlerimizdenmişsinizcesine",
        "Faturamdaki ödeme hatası neden devam ediyor?",
    ]
    for sentence in test_cases:
        enc = tokenizer.encode(sentence)
        dec = tokenizer.decode(enc.ids)
        assert dec == sentence, f"Lossless decode failed for: {sentence}"
        print(f"BPE Test | '{sentence}' -> {len(enc.tokens)} tokens: {enc.tokens}")

    return tokenizer


if __name__ == "__main__":
    train_bpe_tokenizer()
