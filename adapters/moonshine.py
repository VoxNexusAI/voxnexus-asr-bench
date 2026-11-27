"""Moonshine models through ``transformers`` (``moonshine-ai/moonshine-*``, including the ``moonshine-streaming-*``
architecture, which needs transformers >= 5.2).

Notes:
* each checkpoint is monolingual and takes no language argument; the checkpoint's language (from its name: no
  suffix = English, ``-zh`` = Mandarin, ...) must match the benchmark language, otherwise the adapter refuses;
* generation length follows the model card: ``max_length`` = chunk length (seconds) x ``token_limit_per_s`` (6.5
  for English, 13 for Mandarin on the cards). Without it the decoder can loop on a phrase up to the 448-token
  limit. The cap is a trade-off and is kept as the card gives it: it cuts the end off some short or fast
  utterances (a 0.45 s "thank you" gets one token), while a looser cap lets far-field audio loop (adding a
  margin of 4 / 8 / 16 / 32 tokens: AMI ihm 12.75 -> 10.3, SpeechIO ZH00013 19.8 -> 8.5, but AISHELL-5 far
  72.8 -> 76.3 / 79.8 / 87.1 / 101.2);
* one recording at a time (``batch_size`` 1): batched decoding changes the text, not just float noise (AISHELL-5
  far: 3/4 of the transcripts differ between batch 1 and 16, CER 72.8 vs 73.2-75.8 depending on how the shards
  group the recordings), and the length limit would follow the longest recording in the batch;
* "streaming" is the architecture: here each chunk is decoded whole, which is not the vendor's frame-by-frame
  streaming setting.
"""
import numpy as np

SUFFIX_LANG = {"ar": "ar", "de": "de", "ja": "ja", "tl": "fil", "vi": "vi", "es": "es", "bn": "bn", "fr": "fr",
               "ko": "ko", "uk": "uk", "zh": "zh"}


def model_language(model_id: str) -> str:
    base = model_id.rstrip("/").split("/")[-1]
    for suf, lang in SUFFIX_LANG.items():
        if base.endswith("-" + suf):
            return lang
    return "en"


class Adapter:
    def __init__(self, model_id: str, device: str = "cuda:0", dtype: str = "fp16", token_limit_per_s: float = 6.5,
                 batch_size: int = 1):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, dtype={"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]).to(device).eval()
        self.lang, self.token_limit_per_s, self.batch_size = model_language(model_id), float(token_limit_per_s), int(batch_size)

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        if lang != self.lang:
            raise ValueError(f"this Moonshine checkpoint is {self.lang!r}, benchmark language is {lang!r}")
        out = []
        for i in range(0, len(audios), self.batch_size):
            batch = [np.asarray(a, dtype=np.float32) for a in audios[i:i + self.batch_size]]
            inputs = self.processor(batch, sampling_rate=sampling_rate, return_tensors="pt", padding=True)
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            if "input_values" in inputs:
                inputs["input_values"] = inputs["input_values"].to(self.model.dtype)
            sec = max(len(b) for b in batch) / sampling_rate
            with self.torch.no_grad():
                ids = self.model.generate(**inputs, max_length=max(2, int(sec * self.token_limit_per_s)))
            out.extend(t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True))
        return out
