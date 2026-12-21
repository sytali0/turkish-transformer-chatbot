import os
import tempfile

import torch
from peft import PeftModel
from transformers import GPT2Config, GPT2LMHeadModel

from src.dataset import collate_gpt2_dynamic
from src.model import Seq2SeqBiLSTM, create_lora_gpt2


class _DummyTokenizer:
    def __init__(self):
        self._id_to_tok = {0: "[PAD]", 1: "[UNK]", 2: "[BOS]", 3: "[EOS]", 4: "merhaba", 5: "dünya", 6: "nasıl"}

    def id_to_token(self, tid: int) -> str:
        return self._id_to_tok.get(tid, f"t{tid}")

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.id_to_token(i) for i in ids)


def test_collate_gpt2_dynamic_trims_to_multiple_of_8():
    b1 = {
        "input_ids": torch.zeros(32, dtype=torch.long),
        "attention_mask": torch.tensor([1] * 10 + [0] * 22, dtype=torch.long),
        "labels": torch.full((32,), -100, dtype=torch.long),
        "eval_labels": torch.full((32,), -100, dtype=torch.long),
        "target_words": torch.tensor(3),
        "target_chars": torch.tensor(15),
        "girdi_text": "g1",
        "yanit_text": "y1",
        "kaynak": "k1",
    }
    b2 = {
        **b1,
        "attention_mask": torch.tensor([1] * 13 + [0] * 19, dtype=torch.long),
    }
    out = collate_gpt2_dynamic([b1, b2])
    assert out["input_ids"].shape == (2, 16)
    assert out["attention_mask"].shape == (2, 16)


def test_seq2seq_bilstm_forward_and_beam_generate():
    model = Seq2SeqBiLSTM(vocab_size=32, embed_dim=16, hidden_dim=16, num_layers=2, dropout=0.1)
    src = torch.tensor([[2, 4, 5, 3, 0], [2, 6, 3, 0, 0]], dtype=torch.long)
    trg_in = torch.tensor([[2, 4, 5, 6], [2, 5, 3, 0]], dtype=torch.long)
    out = model(src, trg_in, teacher_forcing_ratio=1.0)
    assert out.shape == (2, 4, 32)

    tok = _DummyTokenizer()
    reply, lat, attn, src_toks, gen_toks = model.generate_reply(
        [2, 4, 5, 3],
        tok,
        max_len=10,
        min_len=3,
        num_beams=2,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        device="cpu",
    )
    assert isinstance(reply, str)
    assert lat >= 0.0
    assert attn is not None
    assert attn.shape[1] == len(src_toks)
    assert attn.shape[0] == len(gen_toks)


def test_lora_gpt2_trainable_eos_persists_through_save_load_merge():
    cfg = GPT2Config(vocab_size=64, n_positions=32, n_ctx=32, n_embd=32, n_layer=2, n_head=4, eos_token_id=64)
    base = GPT2LMHeadModel(cfg)
    peft_model = create_lora_gpt2(
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=("c_attn", "c_proj"),
        vocab_size=65,
        train_new_tokens=True,
        base_model=base,
    )

    # Gerçek gradyan adımıyla yeni EOS satırının (64) güncellenip save/load/merge sonrası korunduğunu doğrula
    # (PEFT TrainableTokensWrapper.weight dondurulmuş taban tensörü döndürebildiğinden forward ile okunur.)
    eos_idx = torch.tensor([64], dtype=torch.long)
    with torch.no_grad():
        orig_eos_row = peft_model.get_input_embeddings()(eos_idx).detach().clone().squeeze(0)

    opt = torch.optim.SGD([p for p in peft_model.parameters() if p.requires_grad], lr=5.0)
    inp = torch.tensor([[1, 2, 3, 64]], dtype=torch.long)
    out = peft_model(input_ids=inp, labels=inp)
    out.loss.backward()
    opt.step()

    with torch.no_grad():
        expected_eos = peft_model.get_input_embeddings()(eos_idx).detach().clone().squeeze(0)
    assert not torch.allclose(expected_eos, orig_eos_row, atol=1e-6), "EOS embedding did not update during training!"

    with tempfile.TemporaryDirectory() as tmpdir:
        peft_model.save_pretrained(tmpdir)
        assert os.path.exists(os.path.join(tmpdir, "adapter_config.json"))

        reload_base = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=32, n_ctx=32, n_embd=32, n_layer=2, n_head=4, eos_token_id=64))
        reload_base.resize_token_embeddings(65)
        reload_base.config.vocab_size = 65
        merged = PeftModel.from_pretrained(reload_base, tmpdir).merge_and_unload()
        eos_row = merged.transformer.wte.weight[64].detach()
        assert torch.allclose(eos_row, expected_eos, atol=1e-4)
        # Weight tying doğrula: lm_head[64] == wte[64]
        assert torch.allclose(merged.lm_head.weight[64].detach(), eos_row, atol=1e-4)
