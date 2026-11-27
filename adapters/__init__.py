"""Model adapters.

An adapter is a module ``adapters/<name>.py`` exposing ``class Adapter`` with

    Adapter(**recipe_args)
    transcribe(audios: list[np.ndarray], sampling_rate: int, lang: str) -> list[str]

``audios`` are mono float32 16 kHz chunks (long recordings are already chunked by the harness). Return the
raw model text in the same order -- never normalize it; scoring does that. Raise for an unsupported language
rather than silently decoding with another one.
"""
