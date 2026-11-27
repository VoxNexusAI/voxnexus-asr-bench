"""FunASR models (``funasr`` package): Paraformer, SenseVoice.

Notes:
* ``generate()`` defaults to batch size 1; the batch size is passed explicitly so a call really is one batch.
* SenseVoice output carries rich-text tags ``<|zh|><|NEUTRAL|><|Speech|><|woitn|>``; they are stripped.
* ITN is off: the zh normalizer unifies digit / Chinese-numeral spellings itself.
* ``output_dir=None`` everywhere: otherwise FunASR inherits ``output_dir`` from the model's training config and
  writes into the working directory; ``disable_update=True`` stops a ModelScope update check per process.
"""
import re

import numpy as np

SV_LANG = {"zh": "zh", "en": "en", "yue": "yue", "ja": "ja", "ko": "ko"}
_TAG = re.compile(r"<\|[^|]*\|>")


class Adapter:
    def __init__(self, model_dir: str, device: str = "cuda:0", use_itn: bool = False):
        from funasr import AutoModel
        self.model = AutoModel(model=model_dir, device=device, disable_update=True, output_dir=None, disable_pbar=True)
        self.cls = type(self.model.model).__name__
        if self.cls not in ("Paraformer", "SenseVoiceSmall"):
            raise ValueError(f"funasr adapter: {self.cls} is not supported (Paraformer, SenseVoiceSmall)")
        self.use_itn = use_itn

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        if not audios:
            return []
        waves = [np.asarray(a, dtype=np.float32) for a in audios]
        r = self.model.generate(input=waves, fs=16000, batch_size=len(waves), output_dir=None,
                                language=SV_LANG.get(lang, "auto"), use_itn=self.use_itn)
        if len(r) != len(waves):
            raise RuntimeError(f"funasr returned {len(r)} results for {len(waves)} inputs")
        return [_TAG.sub("", e.get("text", "") if isinstance(e, dict) else str(e)).strip() for e in r]
