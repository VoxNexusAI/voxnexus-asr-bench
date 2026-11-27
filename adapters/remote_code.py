"""Small ``transformers`` models that ship their own code (``trust_remote_code=True``), each used as its model card
shows (``style``):

* ``niagara`` (abr-ai/niagara-*-batch.en): feature extractor -> ``model(input_features, mask=)`` ->
  ``tokenizer.decode_from_logits``; a batch with fewer than 8 feature frames gets empty strings (as in the
  model's Open ASR Leaderboard script).
* ``asr4all`` (futo-org/asr4all-*): CTC with the model's second pass for punctuation/casing on (the card's
  default), one recording at a time. ``op`` = (commit frames, right context frames) at 25 Hz; the card's
  ``transcribe()`` only accepts its published streaming tiers, while the publisher's leaderboard runs use
  ``256,64`` (one full-context window up to 10.24 s, a sliding window beyond), so the body of ``transcribe()`` is
  reproduced here without the tier check.
"""
import numpy as np


class Adapter:
    def __init__(self, model_id: str, style: str, device: str = "cuda:0", asr4all_op: str = "256,64",
                 asr4all_punctuate: bool = True):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer
        self.torch, self.style, self.device = torch, style, device
        if style == "niagara":
            self.fe = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
            if hasattr(self.fe, "to"):
                self.fe = self.fe.to(device)
            self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
            self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        elif style == "asr4all":
            self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(device).eval()
            self.op = tuple(int(x) for x in str(asr4all_op).split(","))
            self.punctuate = asr4all_punctuate
        else:
            raise ValueError(f"unknown style {style!r} (niagara | asr4all)")

    def _asr4all(self, wav):
        m = self.model
        if wav.numel() < 640:
            return ""
        m.encoder.force_op = self.op
        try:
            feat, _ = m.pre(wav.reshape(1, -1).float())
            hidden = m.encoder(feat).hidden
            logits = m.ctc_head(hidden)
        finally:
            m.encoder.force_op = None
        if self.punctuate and m.pcec is not None:
            return m._pcec_decode(logits, hidden)
        out, prev = [], -1
        for i in logits[0].argmax(-1).tolist():
            if i != prev and i != m.config.blank_id and i < len(m.config.vocab):
                out.append(m.config.vocab[i])
            prev = i
        return " ".join("".join(out).split())

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        if not audios:
            return []
        waves = [np.asarray(a, dtype=np.float32).reshape(-1) for a in audios]
        with self.torch.inference_mode():
            if self.style == "niagara":
                feats = self.fe(waves, return_tensors="pt")
                x = feats["input_features"].to(self.device)
                if x.shape[1] < 8:
                    return ["" for _ in waves]
                out = self.model(x, mask=feats["mask"].to(self.device))
                return [str(t) for t in self.tok.decode_from_logits(out["logits"], out["mask"])]
            return [self._asr4all(self.torch.from_numpy(w).to(self.device)) for w in waves]
