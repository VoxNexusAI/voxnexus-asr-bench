"""Dolphin (DataoceanAI, ``dataoceanai-dolphin``): E-Branchformer encoder + Transformer decoder, CTC/attention.

Notes:
* attention decoding (beam 10) with the language token forced; the package's default, attention rescoring, takes
  its candidates from CTC, which is not bound by the language token (on FLEURS ur 38% of the letters came out in
  Devanagari);
* one recording at a time (``batch_size`` 1 in the recipe): batched decoding depends on what else is in the batch
  (zh CER 9.81 one by one vs 8.91 at 16), and batched attention beam search degrades badly;
* trained on segments of at most 30 s, so ``chunk_length_s`` must be <= 30.
"""
import numpy as np

LANG = {"zh": "zh", "ja": "ja", "th": "th", "ru": "ru", "ko": "ko", "id": "id", "vi": "vi", "yue": "ct",
        "hi": "hi", "ur": "ur", "ms": "ms", "ar": "ar", "bn": "bn", "ta": "ta"}


class Adapter:
    def __init__(self, model_dir: str, model_name: str = "base", device: str = "cuda:0", beam_size: int = 10,
                 decoding_method: str = "attention"):
        import torch
        from dolphin.processor import extract_feats
        from dolphin.tokenizer import init_tokenizer
        from dolphin.transcribe import _filter_nonspecial_tokens, load_model
        self.torch, self.device = torch, device
        self.model = load_model(model_name, model_dir, device)
        self.tok = init_tokenizer(self.model.model_configs)
        self._feats, self._nonspecial = extract_feats, _filter_nonspecial_tokens
        self.beam_size, self.method = int(beam_size), decoding_method

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        if lang not in LANG:
            raise ValueError(f"dolphin does not support {lang!r}")
        infos = {"tokenizer": self.tok, "need_timestamp": False, "word_timestamp": False,
                 "langs": [f"<{LANG[lang]}>"] * len(audios), "regions": None}
        with self.torch.inference_mode():
            wavs = [self.torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0) for a in audios]
            batch = self._feats(wavs, self.model.model_configs)
            ret = self.model.decode(methods=[self.method], speech=batch["feats"].to(self.device),
                                    speech_lengths=batch["feats_lengths"].to(self.device), beam_size=self.beam_size, infos=infos)
        return [self.tok.detokenize(self._nonspecial(r.tokens, self.tok))[0].strip() for r in ret[self.method]]
