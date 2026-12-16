"""Geriye dönük uyumluluk sarmalayıcısı; asıl model tanımı `src/model.py` içindedir."""

from src.model import BahdanauAttention, DecoderLSTM, EncoderLSTM, Seq2SeqBiLSTM

EncoderBiLSTM = EncoderLSTM

__all__ = ["EncoderBiLSTM", "EncoderLSTM", "BahdanauAttention", "DecoderLSTM", "Seq2SeqBiLSTM"]
