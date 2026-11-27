"""NVIDIA NeMo ASR models (``.nemo`` files): CTC, RNNT, hybrid RNNT/CTC, Canary (multitask).

Notes:
* hybrid models have two decoder heads with different WER; ``decoder_type`` (default rnnt, as NVIDIA reports)
  must be stated in the recipe;
* Canary needs ``source_lang`` = ``target_lang`` (transcription, not translation). ``pnc`` (punctuation and
  capitalization) is off by default: with ``pnc=yes`` canary-180m-flash returns empty strings on a share of
  NPTEL segments;
* Canary is given temporary 16 kHz wav files of the already-chunked audio, not arrays: passing arrays trips a
  NeMo bug (``'tuple' object has no attribute 'cuts'``) that only shows on some batches.
"""
import tempfile

import numpy as np

CANARY_LANG = {"de": "de", "en": "en", "es": "es", "fr": "fr"}
_HYBRID = ("EncDecHybridRNNTCTCBPEModel", "EncDecHybridRNNTCTCModel")


class Adapter:
    def __init__(self, model_path: str, device: str = "cuda:0", batch_size: int = 16, decoder_type: str = "rnnt",
                 dtype: str = "bf16", canary_pnc: str = "no"):
        import torch
        import nemo.collections.asr as nemo_asr
        self.model = nemo_asr.models.ASRModel.restore_from(model_path, map_location=device).eval()
        self.cls = type(self.model).__name__
        if self.cls in _HYBRID:
            self.model.change_decoding_strategy(decoder_type=decoder_type)
        if dtype in ("fp16", "bf16"):
            self.model = self.model.to(torch.bfloat16 if dtype == "bf16" else torch.float16)
        self.batch_size, self.canary_pnc = int(batch_size), canary_pnc
        self.multitask = self.cls == "EncDecMultiTaskModel"

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        wavs = [np.asarray(a, dtype=np.float32) for a in audios]
        if not self.multitask:
            out = self.model.transcribe(wavs, batch_size=self.batch_size, verbose=False)
        else:
            if lang not in CANARY_LANG:
                raise ValueError(f"canary does not support {lang!r}")
            import soundfile as sf
            with tempfile.TemporaryDirectory(prefix="canary_") as td:
                paths = []
                for i, w in enumerate(wavs):
                    paths.append(f"{td}/{i:05d}.wav"); sf.write(paths[-1], w, sampling_rate, subtype="PCM_16")
                c = CANARY_LANG[lang]
                out = self.model.transcribe(paths, batch_size=self.batch_size, verbose=False,
                                            source_lang=c, target_lang=c, pnc=self.canary_pnc, task="asr")
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], list):   # some versions: (best, all)
            out = out[0]
        return [_text_of(o).strip() for o in out]


def _text_of(o) -> str:
    """NeMo returns str or Hypothesis. Test for the attribute, not its truthiness: an empty Hypothesis.text
    with ``or str(o)`` would turn the whole Hypothesis repr (~400 characters) into the "transcript"."""
    if isinstance(o, str):
        return o
    if hasattr(o, "text"):
        return o.text if isinstance(o.text, str) else ""
    return str(o)
