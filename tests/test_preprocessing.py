import pandas as pd
import pytest

from src.preprocessing import (
    audit_split_leakage,
    clean_dialogue_text,
    group_stratified_split,
    is_natural_dialogue,
)


def test_clean_dialogue_text_removes_html_and_markdown():
    raw = "<b>Merhaba</b> **dünya**! [tıkla](https://example.com)\nYeni satır"
    cleaned = clean_dialogue_text(raw)
    assert cleaned == "Merhaba dünya ! tıkla Yeni satır" or cleaned == "Merhaba dünya! tıkla Yeni satır"


def test_is_natural_dialogue_rejects_noise():
    ok, reason = is_natural_dialogue("Kargom ne zaman gelir?", "Yarın teslim edilecektir.")
    assert ok and reason == "ok"

    ok, reason = is_natural_dialogue("Kod örneği verir misin?", "İşte kod:", raw_tgt="İşte kod:\n```python\nx=1\n```")
    assert not ok and reason == "code_or_latex"

    ok, reason = is_natural_dialogue("Lütfen listele", "Şu adımları izleyin:")
    assert not ok and reason == "dangling_colon"

    ok, reason = is_natural_dialogue("Could you explain this please?", "This is the answer to your question.")
    assert not ok and reason == "english"

    ok, reason = is_natural_dialogue("Tamam, işe yaramazsa ne yapmalıyım?", "Destek ekibine ulaşabilirsiniz.", turn_index=2)
    assert not ok and reason == "anaphoric"


def test_group_stratified_split_eliminates_all_overlap():
    rows = []
    # Aynı yanıtı paylaşan 3 şablonlu soru -> aynı split'te kalmalı
    for i in range(3):
        rows.append({
            "girdi": f"Şablon {i}: kargom nerede acaba?",
            "yanit": "Sipariş numaranızı paylaşabilir misiniz?",
            "kaynak": "customer_service_dialogues",
            "conv_id": f"c_tpl_{i}",
            "orig_split": "",
        })
    # Bağımsız 30 çift
    for i in range(30):
        rows.append({
            "girdi": f"Soru numarası {i} hakkında bilgi verir misin?",
            "yanit": f"Cevap numarası {i} için gerekli açıklamalar aşağıdadır.",
            "kaynak": "ba2han_turkish_chat",
            "conv_id": f"c_ind_{i}",
            "orig_split": "",
        })
    df = pd.DataFrame(rows)
    tr, va, te = group_stratified_split(df, seed=42)
    assert len(tr) + len(va) + len(te) == len(df)
    audit = audit_split_leakage(tr, va, te, strict=True)
    for _, counts in audit.items():
        assert sum(counts.values()) == 0


def test_audit_split_leakage_raises_when_overlap_exists():
    tr = pd.DataFrame([{"girdi": "Merhaba nasılsın", "yanit": "İyiyim teşekkürler"}])
    te = pd.DataFrame([{"girdi": "Farklı soru", "yanit": "İyiyim teşekkürler"}])
    va = pd.DataFrame([{"girdi": "Başka soru", "yanit": "Başka yanıt"}])
    with pytest.raises(AssertionError):
        audit_split_leakage(tr, va, te, strict=True)
