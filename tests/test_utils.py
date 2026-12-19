import math

from src.utils import (
    TurkishRougeTokenizer,
    compute_generation_metrics,
    compute_nll_metrics,
    ends_with_punctuation,
    has_code_or_latex,
    is_anaphoric_start,
    is_likely_english,
    normalize_match_key,
    paired_bootstrap_test,
    turkish_lower,
)


def test_turkish_lower_handles_i_rules():
    assert turkish_lower("İSTANBUL IŞIKLI") == "istanbul ışıklı"


def test_turkish_rouge_tokenizer_preserves_diacritics():
    tok = TurkishRougeTokenizer()
    tokens = tok.tokenize("Çağrı merkezine öğrenci kaydı.")
    assert tokens == ["çağrı", "merkezine", "öğrenci", "kaydı"]


def test_filters_and_normalization():
    assert has_code_or_latex("```python\nprint(1)\n```")
    assert has_code_or_latex("Formül: $$\\frac{1}{2}$$")
    assert not has_code_or_latex("Merhaba, nasıl yardımcı olabilirim?")

    assert is_likely_english("Could you please explain how this works?")
    assert not is_likely_english("Bu siparişin teslimat süresini öğrenebilir miyim?")

    assert is_anaphoric_start("Tamam, deneyeceğim.")
    assert is_anaphoric_start("Evet, ışıklar normal.")
    assert not is_anaphoric_start("Kargom ne zaman teslim edilir?")

    assert normalize_match_key("Merhaba, Nasılsın?!") == "merhaba nasılsın"


def test_ends_with_punctuation():
    assert ends_with_punctuation("Siparişiniz onaylandı.")
    assert ends_with_punctuation("Yardımcı olabilir miyim?")
    assert ends_with_punctuation("Harika!")
    assert not ends_with_punctuation("Bu yanıt yarıda kesil")


def test_compute_generation_metrics_and_nll():
    refs = ["Kargom yarın teslim edilecek.", "Fatura bilginiz güncellendi."]
    hyps = ["Kargom yarın teslim edilecek.", "Fatura bilginiz yenilendi"]
    gm = compute_generation_metrics(refs, hyps)
    assert gm["num_samples"] == 2
    assert gm["rougeL"] > 50.0
    assert gm["ends_with_punct_pct"] == 50.0

    nll = compute_nll_metrics(total_nll=10.0, total_tokens=10, total_words=5, total_chars=40)
    assert math.isclose(nll["loss"], 1.0, rel_tol=1e-4)
    assert math.isclose(nll["token_ppl"], math.e, rel_tol=1e-2)
    assert math.isclose(nll["word_ppl"], math.e**2, rel_tol=1e-2)


def test_paired_bootstrap_test_detects_clear_gain():
    a = [80.0, 82.0, 79.0, 85.0, 81.0] * 10
    b = [40.0, 42.0, 38.0, 45.0, 41.0] * 10
    res = paired_bootstrap_test(a, b, n_boot=500, seed=42)
    assert res["mean_diff"] > 35.0
    assert res["significant_p05"] is True
    assert res["ci95_low"] > 0.0
