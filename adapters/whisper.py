"""Whisper models through ``transformers``: greedy decoding, no timestamps, 30 s window.

Multilingual checkpoints get the target language forced; English-only checkpoints (``*.en``) accept neither
``task`` nor ``language`` and get none. Chunks that hit ``max_new_tokens`` are counted and reported, because a
truncated chunk silently inflates WER.
"""
import numpy as np


class Adapter:
    def __init__(self, model_id: str, device: str = "cuda:0", dtype: str = "fp16", num_beams: int = 1,
                 force_language: bool = True, max_new_tokens: int = 440):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.device = device
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype, attn_implementation="sdpa").to(device).eval()
        self.english_only = getattr(self.model.generation_config, "is_multilingual", True) is False
        self.num_beams, self.force_language, self.max_new_tokens = num_beams, force_language, max_new_tokens
        self.n_chunks = self.n_hit_limit = 0

    def transcribe(self, audios, sampling_rate, lang):
        feats = self.processor.feature_extractor([np.asarray(a, dtype=np.float32) for a in audios],
                                                 sampling_rate=sampling_rate, return_tensors="pt")
        kw = dict(num_beams=self.num_beams, do_sample=False, max_new_tokens=self.max_new_tokens, return_timestamps=False)
        if not self.english_only:
            kw["task"] = "transcribe"
            if self.force_language:
                kw["language"] = lang
        elif lang != "en":
            raise ValueError(f"English-only Whisper checkpoint cannot transcribe {lang!r}")
        with self.torch.inference_mode():
            ids = self.model.generate(feats.input_features.to(self.device, dtype=self.dtype), **kw)
        texts = self.processor.batch_decode(ids, skip_special_tokens=True)
        eos = self.processor.tokenizer.eos_token_id
        hit = sum(1 for row in ids.tolist() if len(row) >= self.max_new_tokens and eos not in row[-2:])
        self.n_chunks += len(texts)
        if hit:
            self.n_hit_limit += hit
            print(f"  ! whisper: {hit}/{len(texts)} chunks hit max_new_tokens (total {self.n_hit_limit}/{self.n_chunks})", flush=True)
        return [t.strip() for t in texts]
