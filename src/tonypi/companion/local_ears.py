"""On-device ears for local models "fallback" / "on": continuous streaming speech recognition, no wake word.

sherpa-onnx streaming zipformer (the model the offline agent already uses) transcribes everything the mic hears;
each utterance ends after 0.7 s of silence and goes to `on_utterance(text)`. The companion engine judges whether it
was meant for Tony, exactly as it does for the cloud voice's transcripts. Only loaded when local models are allowed.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

log = logging.getLogger("tonypi.companion.ears")


class LocalEars:
    def __init__(self, on_utterance: Callable[[str], None]) -> None:
        import sherpa_onnx

        from tonypi.agent.speech import ASR_DIR, HOTWORDS, RATE, _bpe_vocab, _tmp

        self.rate = RATE
        self.on_utterance = on_utterance
        self.asr = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(ASR_DIR / "tokens.txt"),
            encoder=str(ASR_DIR / "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx"),
            decoder=str(ASR_DIR / "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx"),
            joiner=str(ASR_DIR / "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx"),
            num_threads=2, sample_rate=RATE, enable_endpoint_detection=True,
            decoding_method="modified_beam_search", hotwords_score=1.5,
            hotwords_file=_tmp(HOTWORDS), modeling_unit="bpe", bpe_vocab=_bpe_vocab(ASR_DIR / "bpe.model"),
            rule1_min_trailing_silence=2.4,  # silence only: reset
            rule2_min_trailing_silence=0.7,  # a pause after words ends the utterance
            rule3_min_utterance_length=20.0)
        self.stream = self.asr.create_stream()

    def feed(self, samples: np.ndarray) -> None:
        """16 kHz float samples (a recognition thread calls this)."""
        self.stream.accept_waveform(self.rate, samples)
        while self.asr.is_ready(self.stream):
            self.asr.decode_stream(self.stream)
        if self.asr.is_endpoint(self.stream):
            text = (self.asr.get_result(self.stream) or "").strip()
            self.asr.reset(self.stream)
            if text:
                text = text.lower()
                log.info("local ears: %r", text)
                try:
                    self.on_utterance(text)
                except Exception:
                    log.exception("local ears callback")
