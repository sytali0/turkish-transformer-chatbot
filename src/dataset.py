"""
PyTorch Dataset ve DataLoader Modülü (Ön-Tokenize Edilmiş Hızlı Boru Hattı).
Seq2Seq Bi-LSTM (12k BPE) ve Turkish-GPT-2 (50k BPE) için veri hazırlığını yürütür.
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

from src.utils import DEFAULT_SEED, PROMPT_TEMPLATE, tokenize_turkish_words


def _stratified_df(df: pd.DataFrame, subset_size: Optional[int], seed: int = DEFAULT_SEED) -> pd.DataFrame:
    if subset_size is None or subset_size >= len(df):
        return df
    if "kaynak" in df.columns and df["kaynak"].value_counts().min() >= 2:
        _, sub = train_test_split(df, test_size=subset_size, random_state=seed, stratify=df["kaynak"])
        return sub.reset_index(drop=True)
    return df.sample(n=subset_size, random_state=seed).reset_index(drop=True)


def collate_gpt2_dynamic(batch: list[dict]) -> dict:
    """Her mini-yığını gerçek maksimum uzunluğa göre (8'in katına) kırpan dinamik harmanlayıcı."""
    attn = torch.stack([b["attention_mask"] for b in batch])
    max_real = int(attn.sum(dim=1).max().item())
    max_cap = batch[0]["input_ids"].shape[0]
    trim_len = max(8, min(max_cap, ((max_real + 7) // 8) * 8))
    return {
        "input_ids": torch.stack([b["input_ids"][:trim_len] for b in batch]),
        "attention_mask": attn[:, :trim_len],
        "labels": torch.stack([b["labels"][:trim_len] for b in batch]),
        "eval_labels": torch.stack([b["eval_labels"][:trim_len] for b in batch]),
        "target_words": torch.stack([b["target_words"] for b in batch]),
        "target_chars": torch.stack([b["target_chars"] for b in batch]),
        "girdi_text": [b["girdi_text"] for b in batch],
        "yanit_text": [b["yanit_text"] for b in batch],
        "kaynak": [b["kaynak"] for b in batch],
    }


class TurkishBiLSTMDataset(Dataset):
    """12k BPE tokenizer ile ön-tokenize edilmiş Seq2Seq Bi-LSTM veri kümesi."""

    def __init__(
        self,
        csv_file: str,
        tokenizer_file: str = "tokenizer/turkish_bpe_12k.json",
        max_len: int = 48,
        subset_size: Optional[int] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Veri dosyası bulunamadı: {csv_file}")

        df = _stratified_df(pd.read_csv(csv_file), subset_size=subset_size, seed=seed)
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.max_len = max_len

        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.unk_id = self.tokenizer.token_to_id("[UNK]")
        self.bos_id = self.tokenizer.token_to_id("[BOS]")
        self.eos_id = self.tokenizer.token_to_id("[EOS]")

        self.src_texts = [str(x).strip() for x in df["girdi"].tolist()]
        self.tgt_texts = [str(x).strip() for x in df["yanit"].tolist()]
        self.sources = (
            [str(x).strip() for x in df["kaynak"].tolist()]
            if "kaynak" in df.columns
            else ["unknown"] * len(df)
        )

        # Toplu ön-tokenizasyon (Eğitim döngüsünde CPU darboğazını kaldırır)
        enc_batch = self.tokenizer.encode_batch(self.src_texts)
        dec_batch = self.tokenizer.encode_batch(self.tgt_texts)

        n = len(df)
        self.encoder_inputs = torch.full((n, max_len), self.pad_id, dtype=torch.long)
        self.decoder_inputs = torch.full((n, max_len), self.pad_id, dtype=torch.long)
        self.targets = torch.full((n, max_len), self.pad_id, dtype=torch.long)
        self.target_words = torch.zeros(n, dtype=torch.long)
        self.target_chars = torch.zeros(n, dtype=torch.long)

        for i, (enc_obj, dec_obj) in enumerate(zip(enc_batch, dec_batch)):
            enc_ids = enc_obj.ids[: max_len - 2]
            dec_ids = dec_obj.ids[: max_len - 1]

            enc_seq = [self.bos_id] + enc_ids + [self.eos_id]
            dec_seq = [self.bos_id] + dec_ids
            tgt_seq = dec_ids + [self.eos_id]

            self.encoder_inputs[i, : len(enc_seq)] = torch.tensor(enc_seq, dtype=torch.long)
            self.decoder_inputs[i, : len(dec_seq)] = torch.tensor(dec_seq, dtype=torch.long)
            self.targets[i, : len(tgt_seq)] = torch.tensor(tgt_seq, dtype=torch.long)

            kept_text = self.tokenizer.decode(dec_ids).strip()
            self.target_words[i] = max(1, len(tokenize_turkish_words(kept_text)))
            self.target_chars[i] = max(1, len(kept_text))

    def __len__(self) -> int:
        return len(self.src_texts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "encoder_input": self.encoder_inputs[idx],
            "decoder_input": self.decoder_inputs[idx],
            "target": self.targets[idx],
            "target_words": self.target_words[idx],
            "target_chars": self.target_chars[idx],
            "src_text": self.src_texts[idx],
            "tgt_text": self.tgt_texts[idx],
            "kaynak": self.sources[idx],
        }


class TurkishGPT2DialogueDataset(Dataset):
    """Turkish-GPT-2 için ön-tokenize edilmiş, prompt maskeleme destekli diyalog veri kümesi."""

    def __init__(
        self,
        csv_file: str,
        tokenizer,
        max_len: int = 112,
        mask_prompt: bool = True,
        subset_size: Optional[int] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Veri dosyası bulunamadı: {csv_file}")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        df = _stratified_df(pd.read_csv(csv_file), subset_size=subset_size, seed=seed)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_prompt = mask_prompt

        self.girdi_texts = [str(x).strip() for x in df["girdi"].tolist()]
        self.yanit_texts = [str(x).strip() for x in df["yanit"].tolist()]
        self.sources = (
            [str(x).strip() for x in df["kaynak"].tolist()]
            if "kaynak" in df.columns
            else ["unknown"] * len(df)
        )

        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id
        prompts = [PROMPT_TEMPLATE.format(girdi=g) for g in self.girdi_texts]

        prompt_enc = tokenizer(prompts, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        reply_enc = tokenizer(self.yanit_texts, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

        n = len(df)
        self.input_ids = torch.full((n, max_len), pad_id, dtype=torch.long)
        self.attention_mask = torch.zeros((n, max_len), dtype=torch.long)
        self.labels = torch.full((n, max_len), -100, dtype=torch.long)
        self.eval_labels = torch.full((n, max_len), -100, dtype=torch.long)
        self.target_words = torch.zeros(n, dtype=torch.long)
        self.target_chars = torch.zeros(n, dtype=torch.long)

        min_reply_budget = max(12, max_len // 3)
        for i, (p_ids, r_ids_raw) in enumerate(zip(prompt_enc, reply_enc)):
            r_ids = r_ids_raw + [eos_id]
            if len(p_ids) + len(r_ids) > max_len:
                # Yanıt için yeterli bütçe bırakacak şekilde prompt'u kırp, kalan olursa yanıtı kes
                reserve = min(len(r_ids), min_reply_budget)
                max_p = max(4, max_len - reserve)
                p_kept = p_ids[:max_p]
                rem = max_len - len(p_kept)
                if len(r_ids) > rem:
                    r_kept = r_ids[: max(1, rem - 1)] + [eos_id]
                else:
                    r_kept = r_ids
            else:
                p_kept = p_ids
                r_kept = r_ids

            full_ids = p_kept + r_kept
            seq_len = len(full_ids)
            p_len = len(p_kept)

            self.input_ids[i, :seq_len] = torch.tensor(full_ids, dtype=torch.long)
            self.attention_mask[i, :seq_len] = 1

            # Doğrulama / adil kıyaslama için yanıt-odaklı eval_labels
            self.eval_labels[i, p_len:seq_len] = torch.tensor(r_kept, dtype=torch.long)
            if mask_prompt:
                self.labels[i, p_len:seq_len] = torch.tensor(r_kept, dtype=torch.long)
            else:
                self.labels[i, :seq_len] = torch.tensor(full_ids, dtype=torch.long)

            kept_reply_no_eos = r_kept[:-1] if (r_kept and r_kept[-1] == eos_id) else r_kept
            kept_text = tokenizer.decode(kept_reply_no_eos, skip_special_tokens=True).strip()
            self.target_words[i] = max(1, len(tokenize_turkish_words(kept_text)))
            self.target_chars[i] = max(1, len(kept_text))

    def __len__(self) -> int:
        return len(self.girdi_texts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
            "eval_labels": self.eval_labels[idx],
            "target_words": self.target_words[idx],
            "target_chars": self.target_chars[idx],
            "girdi_text": self.girdi_texts[idx],
            "yanit_text": self.yanit_texts[idx],
            "kaynak": self.sources[idx],
        }


def get_bilstm_loaders(
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    tokenizer_file: str = "tokenizer/turkish_bpe_12k.json",
    batch_size: int = 128,
    max_len: int = 48,
    train_subset_size: Optional[int] = None,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, DataLoader]:
    """Seq2Seq Bi-LSTM için Train ve Validation DataLoader nesnelerini oluşturur."""
    train_ds = TurkishBiLSTMDataset(
        train_csv, tokenizer_file=tokenizer_file, max_len=max_len, subset_size=train_subset_size, seed=seed
    )
    val_ds = TurkishBiLSTMDataset(val_csv, tokenizer_file=tokenizer_file, max_len=max_len)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin)
    return train_loader, val_loader


def get_gpt2_loaders(
    tokenizer,
    train_csv: str = "data/train.csv",
    val_csv: str = "data/val.csv",
    batch_size: int = 16,
    max_len: int = 112,
    mask_prompt: bool = True,
    train_subset_size: Optional[int] = None,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, DataLoader]:
    """Turkish-GPT-2 için dinamik dolgulu Train ve Validation DataLoader nesnelerini oluşturur."""
    train_ds = TurkishGPT2DialogueDataset(
        train_csv, tokenizer, max_len=max_len, mask_prompt=mask_prompt, subset_size=train_subset_size, seed=seed
    )
    val_ds = TurkishGPT2DialogueDataset(val_csv, tokenizer, max_len=max_len, mask_prompt=True)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin, collate_fn=collate_gpt2_dynamic
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin, collate_fn=collate_gpt2_dynamic
    )
    return train_loader, val_loader
