"""sherpa-onnx models: zipformer transducers (offline and streaming), streaming zipformer CTC, offline Paraformer.

Which recognizer is built:
* ``encoder`` + ``decoder`` + ``joiner``  -> transducer, ``mode`` offline or streaming;
* ``model`` with ``model_type: zipformer2_ctc``  -> streaming zipformer CTC (greedy only);
* ``model`` with ``model_type: paraformer``      -> offline Paraformer.

Notes:
* the language argument is ignored: these are acoustic models whose language comes from training;
* audio shorter than 0.5 s is padded with silence to 0.5 s: with too few frames the encoder front-end fails and
  takes the whole batch with it;
* streaming: after the audio, ``tail_pad_s`` seconds of silence are fed before ``input_finished()``, otherwise the
  last chunk is never decoded and sentence ends are lost. ``auto`` = one chunk plus the right context, read from the
  encoder's ONNX metadata ``T`` (10 ms feature frames), rounded up to 0.1 s -- the amount icefall's own
  ``streaming_decode.py`` pads. Too much padding makes some models emit words in the silence, so a recipe may set a
  number instead. On GPU all streams of a batch advance together (much faster than one by one; same result);
* offline transducers: the encoder's time axis must be dynamic. An export with a fixed number of frames would need
  every input padded to that length, and sherpa then tells the model the padding is speech (WER roughly doubles
  without any error), so such a model is refused.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MIN_S = 0.5


def onnx_metadata(path: str) -> dict:
    """``metadata_props`` of an ONNX file (ModelProto field 14), read without the onnx package: top-level fields are
    scanned in order and large ones (the graph) are skipped by length."""
    def varint(f):
        r = s = 0
        while True:
            b = f.read(1)
            if not b:
                raise EOFError
            r |= (b[0] & 0x7F) << s; s += 7
            if b[0] < 0x80:
                return r

    def entry(buf):
        i, kv = 0, {}
        while i < len(buf):
            t = s = 0
            while True:
                c = buf[i]; i += 1; t |= (c & 0x7F) << s; s += 7
                if c < 0x80:
                    break
            n = s = 0
            while True:
                c = buf[i]; i += 1; n |= (c & 0x7F) << s; s += 7
                if c < 0x80:
                    break
            kv[t >> 3] = buf[i:i + n].decode("utf-8", "replace"); i += n
        return kv.get(1), kv.get(2)

    out = {}
    with open(path, "rb") as f:
        while True:
            try:
                tag = varint(f)
            except EOFError:
                break
            field, wt = tag >> 3, tag & 7
            if wt == 0:
                varint(f)
            elif wt == 1:
                f.seek(8, 1)
            elif wt == 5:
                f.seek(4, 1)
            elif wt == 2:
                n = varint(f)
                if field == 14:
                    k, v = entry(f.read(n))
                    if k is not None:
                        out[k] = v
                else:
                    f.seek(n, 1)
            else:
                break
    return out


def auto_tail_pad_s(model_path: str) -> float:
    md = onnx_metadata(model_path)
    if "T" not in md:
        raise ValueError(f"{model_path}: no `T` in the ONNX metadata; set tail_pad_s explicitly in the recipe")
    return math.ceil(int(md["T"]) / 10.0) / 10.0


class Adapter:
    def __init__(self, tokens: str, encoder: str = "", decoder: str = "", joiner: str = "", model: str = "",
                 model_type: str = "", mode: str = "offline", decoding_method: str = "modified_beam_search",
                 max_active_paths: int = 4, blank_penalty: float = 0.0, tail_pad_s="auto", provider: str = "cuda",
                 num_threads: int = 4, prep_workers: int = 8):
        import sherpa_onnx
        self.mode, self.provider = mode, provider
        common = dict(tokens=tokens, num_threads=num_threads, provider=provider)
        if model:
            if model_type == "paraformer":
                if mode != "offline":
                    raise ValueError("sherpa-onnx Paraformer is offline only")
                self.rec = sherpa_onnx.OfflineRecognizer.from_paraformer(paraformer=model, decoding_method="greedy_search", **common)
            elif model_type == "zipformer2_ctc":
                if mode != "streaming":
                    raise ValueError("zipformer2_ctc exports are streaming models")
                self.rec = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(model=model, decoding_method="greedy_search", **common)
            else:
                raise ValueError(f"model_type must be paraformer or zipformer2_ctc, got {model_type!r}")
        else:
            kw = dict(encoder=encoder, decoder=decoder, joiner=joiner, decoding_method=decoding_method,
                      max_active_paths=int(max_active_paths), blank_penalty=float(blank_penalty), **common)
            cls = sherpa_onnx.OfflineRecognizer if mode == "offline" else sherpa_onnx.OnlineRecognizer
            self.rec = cls.from_transducer(**kw)
        if mode == "streaming":
            pad = auto_tail_pad_s(model or encoder) if str(tail_pad_s) == "auto" else float(tail_pad_s)
            self.tail = np.zeros(int(round(16000 * pad)), dtype=np.float32)
            print(f"[sherpa-onnx] streaming tail padding {pad:.2f} s ({tail_pad_s})", flush=True)
        self.pool = ThreadPoolExecutor(max(1, int(prep_workers)))
        if mode == "offline" and not model:
            self._check_dynamic_time_axis()

    def _check_dynamic_time_axis(self):
        st = self.rec.create_stream()
        st.accept_waveform(16000, np.zeros(int(16000 * 1.23), dtype=np.float32))
        try:
            self.rec.decode_stream(st)
        except Exception as e:
            if "invalid dimensions for input" in str(e):
                raise RuntimeError("encoder has a fixed time axis; re-export it with a dynamic one") from None
            raise

    @staticmethod
    def _pad(a):
        a = np.asarray(a, dtype=np.float32)
        n = int(16000 * MIN_S)
        return a if len(a) >= n else np.concatenate([a, np.zeros(n - len(a), dtype=np.float32)])

    def _offline_stream(self, a):
        st = self.rec.create_stream()
        st.accept_waveform(16000, self._pad(a))
        return st

    def _online_stream(self, a):
        st = self.rec.create_stream()
        st.accept_waveform(16000, self._pad(a))
        st.accept_waveform(16000, self.tail)
        st.input_finished()
        return st

    def transcribe(self, audios, sampling_rate, lang):
        assert sampling_rate == 16000
        if not audios:
            return []
        if self.mode == "offline":
            streams = list(self.pool.map(self._offline_stream, audios))   # feature extraction releases the GIL
            self.rec.decode_streams(streams)
            return [st.result.text for st in streams]
        streams = list(self.pool.map(self._online_stream, audios))
        if self.provider == "cpu":
            for st in streams:
                while self.rec.is_ready(st):
                    self.rec.decode_stream(st)
        else:
            while True:
                ready = [st for st in streams if self.rec.is_ready(st)]
                if not ready:
                    break
                self.rec.decode_streams(ready)
        return [self.rec.get_result(st) for st in streams]
