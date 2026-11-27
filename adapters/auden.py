"""Auden models (AudenAI, e.g. ``auden-asr-zh-en``: Zipformer + pruned RNNT, greedy) through the official ``auden``
package (github.com/AudenAI/Auden), whose source directory is put on ``sys.path`` (``auden_src``).

Notes:
* no language argument: decoding is language-agnostic;
* one recording at a time (``batch_size`` 1): zero-padding a batch changes the decoded text, not just float noise;
* chunks shorter than 0.5 s are padded with silence (one or two fbank frames crash the front-end conv);
* ``auden`` imports k2 unconditionally, but inference only needs two activation functions; without k2 the
  stand-in in ``adapters/_k2_stub`` provides them.
"""
import inspect
import os
import sys

import numpy as np


class Adapter:
    def __init__(self, model_dir: str, auden_src: str, device: str = "cuda:0", batch_size: int = 1):
        import torch
        if auden_src not in sys.path:
            sys.path.append(auden_src)
        try:
            import k2  # noqa: F401
        except ImportError:
            sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_k2_stub"))
        from auden.auto.auto_model import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_dir).to(device).eval()
        self.batch_size = int(batch_size)
        params = inspect.signature(self.model.generate).parameters
        self.kw = {k: v for k, v in (("task", "transcribe"), ("return_timestamps", False)) if k in params}

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        waves = []
        for a in audios:
            w = np.asarray(a, dtype=np.float32)
            waves.append(w if len(w) >= 8000 else np.pad(w, (0, 8000 - len(w))))
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(waves), self.batch_size):
                r = self.model.generate([self.torch.from_numpy(w) for w in waves[i:i + self.batch_size]], **self.kw)
                out.extend(r["hypotheses"] if isinstance(r, dict) else r)
        return [str(t).strip() for t in out]
