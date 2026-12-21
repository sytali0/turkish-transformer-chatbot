"""
Proje Modelleri:
1. Klasik Baseline: TF-IDF + Kosinüs Benzerliği Getirme Tabanlı (Retrieval) Chatbot
2. DL Baseline: Yapılandırılabilir 2 Katmanlı Seq2Seq (Bi-)LSTM + Bahdanau Attention
   - Beam Search (num_beams=2) + no_repeat_ngram_size=3 + repetition_penalty ile GPT-2'ye özdeş decoding.
3. DL Model 1 & 2 Yardımcıları: Full Fine-Tuned Turkish-GPT-2 ve LoRA / PEFT Turkish-GPT-2
   - Düzeltme (v2): resize_token_embeddings sonrası yeni eklenen <eos> belirteci
     PEFT `trainable_token_indices` ile eğitilebilir kılınarak LoRA'nın durmayı öğrenmesi sağlanır.
"""

from __future__ import annotations

import os
import pickle
import random
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import PROMPT_TEMPLATE, turkish_lower

DEFAULT_GPT2_MODEL = "redrussianarmy/gpt2-turkish-cased"


def _blocked_ngram_next_tokens(generated_ids: list[int], n: int) -> set[int]:
    """no_repeat_ngram_size için bir sonraki adımda yasaklanacak token kümesini döndürür."""
    if n <= 1 or len(generated_ids) < n - 1:
        return set()
    prefix = tuple(generated_ids[-(n - 1) :])
    banned: set[int] = set()
    for i in range(len(generated_ids) - n + 1):
        if tuple(generated_ids[i : i + n - 1]) == prefix:
            banned.add(generated_ids[i + n - 1])
    return banned


class TFIDFRetrievalChatbot:
    """Eğitim sorularını TF-IDF vektör uzayında indeksleyen klasik (non-DL) temel model."""

    def __init__(self, max_features: int = 50000) -> None:
        self.vectorizer = TfidfVectorizer(
            preprocessor=turkish_lower,
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
        )
        self.train_matrix = None
        self.train_responses: list[str] = []

    def fit(self, questions: list[str], responses: list[str]) -> float:
        """Eğitim soru-cevap çiftlerini indeksler ve eğitim süresini (sn) döndürür."""
        t0 = time.perf_counter()
        self.train_responses = list(responses)
        self.train_matrix = self.vectorizer.fit_transform(questions)
        return round(time.perf_counter() - t0, 2)

    def generate_reply(self, query: str) -> tuple[str, float, float]:
        """En yüksek kosinüs benzerliğine sahip eğitim yanıtını döndürür."""
        t0 = time.perf_counter()
        q_vec = self.vectorizer.transform([query])
        sims = (self.train_matrix @ q_vec.T).toarray().ravel()
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return self.train_responses[best_idx], round(lat_ms, 2), round(best_sim, 4)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "TFIDFRetrievalChatbot":
        with open(path, "rb") as f:
            return pickle.load(f)


class EncoderLSTM(nn.Module):
    """Tek veya çift yönlü çok katmanlı LSTM Kodlayıcı."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_id: int = 0,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.enc_out_dim = hidden_dim * (2 if bidirectional else 1)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        if bidirectional:
            self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
            self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, src: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        if not self.bidirectional:
            return outputs, hidden, cell

        hidden_cat, cell_cat = [], []
        for i in range(self.num_layers):
            h_pair = torch.cat((hidden[2 * i], hidden[2 * i + 1]), dim=1)
            c_pair = torch.cat((cell[2 * i], cell[2 * i + 1]), dim=1)
            hidden_cat.append(torch.tanh(self.fc_hidden(h_pair)))
            cell_cat.append(torch.tanh(self.fc_cell(c_pair)))
        return outputs, torch.stack(hidden_cat, dim=0), torch.stack(cell_cat, dim=0)


class BahdanauAttention(nn.Module):
    """FP16/BF16 güvenli Bahdanau (Additive) Dikkat Mekanizması."""

    def __init__(self, hidden_dim: int = 256, enc_out_dim: int = 512) -> None:
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.U_a = nn.Linear(enc_out_dim, hidden_dim, bias=False)
        self.v_a = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        src_len = encoder_outputs.shape[1]
        dec_rep = decoder_hidden.unsqueeze(1).expand(-1, src_len, -1)
        energy = torch.tanh(self.W_a(dec_rep) + self.U_a(encoder_outputs))
        scores = self.v_a(energy).squeeze(2)

        if mask is not None:
            neg_inf = torch.finfo(scores.dtype).min
            scores = scores.masked_fill(mask == 0, neg_inf)

        attn_weights = F.softmax(scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)
        return context, attn_weights


class DecoderLSTM(nn.Module):
    """Opsiyonel Bahdanau Dikkat destekli çok katmanlı LSTM Kod Çözücü."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        enc_out_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_id: int = 0,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hidden_dim, enc_out_dim) if use_attention else None

        rnn_in_dim = embed_dim + (enc_out_dim if use_attention else 0)
        self.rnn = nn.LSTM(
            input_size=rnn_in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        fc_in_dim = hidden_dim + embed_dim + (enc_out_dim if use_attention else 0)
        self.fc_out = nn.Linear(fc_in_dim, vocab_size)

    def forward(
        self,
        input_step: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        input_step = input_step.unsqueeze(1)
        embedded = self.dropout(self.embedding(input_step))

        if self.use_attention and self.attention is not None:
            context, attn_weights = self.attention(hidden[-1], encoder_outputs, mask)
            rnn_input = torch.cat((embedded, context), dim=2)
            output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
            concat_out = torch.cat((output.squeeze(1), context.squeeze(1), embedded.squeeze(1)), dim=1)
        else:
            attn_weights = None
            output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
            concat_out = torch.cat((output.squeeze(1), embedded.squeeze(1)), dim=1)

        prediction = self.fc_out(concat_out)
        return prediction, hidden, cell, attn_weights


class Seq2SeqBiLSTM(nn.Module):
    """Ablasyon ve temel kıyaslama için yapılandırılabilir Seq2Seq (Bi-)LSTM + Bahdanau Attention."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        pad_id: int = 0,
        bos_id: int = 2,
        eos_id: int = 3,
        bidirectional: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.vocab_size = vocab_size
        self.bidirectional = bidirectional
        self.use_attention = use_attention

        self.encoder = EncoderLSTM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
            bidirectional=bidirectional,
        )
        self.decoder = DecoderLSTM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            enc_out_dim=self.encoder.enc_out_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
            use_attention=use_attention,
        )

    def forward(self, src: torch.Tensor, trg_in: torch.Tensor, teacher_forcing_ratio: float = 0.5):
        trg_len = trg_in.shape[1]
        mask = src != self.pad_id
        encoder_outputs, hidden, cell = self.encoder(src)

        input_step = trg_in[:, 0]
        step_outputs = []
        for t in range(trg_len):
            prediction, hidden, cell, _ = self.decoder(input_step, hidden, cell, encoder_outputs, mask)
            step_outputs.append(prediction)
            if t + 1 < trg_len:
                if teacher_forcing_ratio >= 1.0 or (
                    teacher_forcing_ratio > 0.0 and random.random() < teacher_forcing_ratio
                ):
                    input_step = trg_in[:, t + 1]
                else:
                    input_step = prediction.argmax(1)

        return torch.stack(step_outputs, dim=1)

    @torch.no_grad()
    def generate_reply(
        self,
        src_ids: list[int],
        tokenizer,
        max_len: int = 48,
        min_len: int = 5,
        num_beams: int = 2,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        device: str | torch.device = "cpu",
    ):
        """Beam search + n-gram engeli + tekrar cezası ile yanıt üretir (GPT-2 decoding ile özdeş)."""
        self.eval()
        dev = torch.device(device)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=dev)
        mask = src_tensor != self.pad_id
        encoder_outputs, hidden, cell = self.encoder(src_tensor)
        bos_step = torch.tensor([self.bos_id], dtype=torch.long, device=dev)

        def _apply_constraints(logits_1d: torch.Tensor, seq_ids: list[int], step_idx: int) -> torch.Tensor:
            out = logits_1d.clone()
            if repetition_penalty != 1.0 and seq_ids:
                for prev_id in set(seq_ids):
                    val = out[prev_id]
                    out[prev_id] = val * repetition_penalty if val < 0 else val / repetition_penalty
            if no_repeat_ngram_size > 1:
                for banned_id in _blocked_ngram_next_tokens(seq_ids, no_repeat_ngram_size):
                    out[banned_id] = -1e4
            if step_idx < min_len:
                out[self.eos_id] = -1e4
            out[self.pad_id] = -1e4
            out[self.bos_id] = -1e4
            return out

        beams = [(0.0, [], False, hidden, cell, bos_step, [])]
        for step in range(max_len):
            candidates = []
            all_ended = True
            for score, seq_ids, ended, h_s, c_s, inp_s, attn_rows in beams:
                if ended:
                    candidates.append((score, seq_ids, True, h_s, c_s, inp_s, attn_rows))
                    continue
                all_ended = False
                pred, next_h, next_c, attn_w = self.decoder(inp_s, h_s, c_s, encoder_outputs, mask)
                adj_logits = _apply_constraints(pred[0], seq_ids, step)
                log_probs = F.log_softmax(adj_logits, dim=-1)
                k = max(1, num_beams)
                topk_lp, topk_idx = torch.topk(log_probs, k=k)
                attn_np = attn_w.squeeze(0).detach().cpu().numpy() if attn_w is not None else None

                for lp, tok_t in zip(topk_lp.tolist(), topk_idx.tolist()):
                    new_rows = attn_rows + ([attn_np] if (attn_np is not None and tok_t != self.eos_id) else [])
                    if tok_t == self.eos_id or tok_t == self.pad_id:
                        candidates.append((score + lp, seq_ids, True, next_h, next_c, inp_s, new_rows))
                    else:
                        next_inp = torch.tensor([tok_t], dtype=torch.long, device=dev)
                        candidates.append((score + lp, seq_ids + [tok_t], False, next_h, next_c, next_inp, new_rows))

            if all_ended:
                break
            candidates.sort(key=lambda item: item[0] / max(1, len(item[1])), reverse=True)
            beams = candidates[: max(1, num_beams)]

        best_beam = max(beams, key=lambda item: item[0] / max(1, len(item[1])))
        generated_ids = best_beam[1]
        best_attn_rows = best_beam[6]

        if dev.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        reply_text = tokenizer.decode(generated_ids).strip()

        src_tokens = [tokenizer.id_to_token(tid) or "[UNK]" for tid in src_ids]
        gen_tokens = [tokenizer.id_to_token(tid) or "[UNK]" for tid in generated_ids]
        attn_matrix = np.stack(best_attn_rows, axis=0) if best_attn_rows else None
        return reply_text, round(latency_ms, 2), attn_matrix, src_tokens, gen_tokens


def create_lora_gpt2(
    model_name: str = DEFAULT_GPT2_MODEL,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: tuple[str, ...] = ("c_attn", "c_proj"),
    vocab_size: Optional[int] = None,
    train_new_tokens: bool = True,
    base_model=None,
):
    """Turkish-GPT-2 üzerinde LoRA/PEFT modeli oluşturur; eklenen EOS token'ını eğitilebilir kılar."""
    if base_model is None:
        base_model = AutoModelForCausalLM.from_pretrained(model_name)

    orig_vocab_size = int(base_model.config.vocab_size)
    new_token_ids: list[int] = []
    if vocab_size is not None and vocab_size > orig_vocab_size:
        base_model.resize_token_embeddings(vocab_size)
        new_token_ids = list(range(orig_vocab_size, vocab_size))
        base_model.config.vocab_size = vocab_size

    if getattr(base_model.config, "eos_token_id", None) is not None:
        base_model.config.pad_token_id = base_model.config.eos_token_id

    lora_kwargs = {
        "task_type": TaskType.CAUSAL_LM,
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": list(target_modules),
        "lora_dropout": lora_dropout,
        "bias": "none",
        "fan_in_fan_out": True,
    }
    if train_new_tokens and new_token_ids:
        # Düz liste verildiğinde PEFT otomatik olarak modelin girdi gömme katmanını (`wte`) hedefler;
        # GPT-2'de `wte` ve `lm_head` ağırlık paylaşımı (weight tying) ile bağlıdır.
        lora_kwargs["trainable_token_indices"] = new_token_ids

    lora_config = LoraConfig(**lora_kwargs)
    return get_peft_model(base_model, lora_config)


def load_gpt2_checkpoint(
    model_path: str,
    device: torch.device,
    is_lora: bool = False,
    base_model_name: str = DEFAULT_GPT2_MODEL,
    attn_implementation: str = "sdpa",
):
    """Kayıtlı Full FT, LoRA veya Zero-Shot Turkish-GPT-2 modelini çıkarım/XAI için yükler."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_path if os.path.exists(os.path.join(model_path, "tokenizer_config.json")) else base_model_name
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_lora:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, attn_implementation=attn_implementation
        )
        if len(tokenizer) > base_model.config.vocab_size:
            base_model.resize_token_embeddings(len(tokenizer))
            base_model.config.vocab_size = len(tokenizer)
        base_model.config.pad_token_id = tokenizer.eos_token_id
        model = PeftModel.from_pretrained(base_model, model_path).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, attn_implementation=attn_implementation
        )
        if len(tokenizer) > model.config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
            model.config.vocab_size = len(tokenizer)
        model.config.pad_token_id = tokenizer.eos_token_id

    model = model.to(device)
    if device.type == "cuda":
        model = model.to(dtype=torch.float16)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_gpt2_reply(
    model,
    tokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 48,
    min_new_tokens: int = 5,
    num_beams: int = 2,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 3,
    prompt_max_length: int = 80,
) -> tuple[str, float]:
    """Eğitimle birebir aynı şablonda GPT-2 yanıtı üretir (EOS yasağı olmadan)."""
    prompt = PROMPT_TEMPLATE.format(girdi=question.strip())
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=prompt_max_length).to(device)

    gen_kwargs = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
        "num_beams": 1 if do_sample else num_beams,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen_ids = model.generate(**gen_kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0

    reply_ids = gen_ids[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
    reply = reply.lstrip("\r\n ").split("\n")[0].split("Kullanıcı:")[0].strip()
    return reply, round(lat_ms, 2)
