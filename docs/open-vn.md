# Open VN benchmark (v1)

Open VN is the benchmark of the VoxNexus-ASR technical report (Section 4 and Appendix A). It has two halves,
scored separately:

| | Open VN Mandarin (`zh`) | Open VN English (`en`) |
|---|---|---|
| Evaluation units (leaves) | 56 | 60 |
| Components | 20 | 27 |
| Duration (scored utterances) | ≈380.0 h | ≈865.6 h |
| Scored utterances | 286,255 | 249,086 |
| Scenario groups | read, conversation, accent, domain-specific, code-switching, child & senior | read, conversation, accent, domain-specific, leaderboard-aligned |
| Metric | MER (macro average over components) | WER (macro average over components) |

The definitions are `benchmarks/zh.yaml` and `benchmarks/en.yaml`; everything below can be recomputed from them and
from the `corpora/<corpus>/prepare.py` scripts. The command-line ids are `zh` and `en`
(`python -m bench score --benchmark zh ...`).

**Difference from the report snapshot.** The report's Table 2 gives 286,237 Mandarin scored utterances: the results
in the report were produced on an internal copy that had 18 SpeechIO utterances set aside for review. This release
keeps them as published (286,255). The effect on the Mandarin macro score is about 0.001; English counts and hours
are identical.

## Structure

```
benchmark ─ group ─ component ─ leaf (evaluation unit)
```

- A **leaf** is one prepared directory (`<corpus>/<lang>/<split>[/<subset>]`) with a `manifest.jsonl`; it is the unit
  that gets an error rate.
- A **component** is one test set in the macro average. Most components are a single leaf; a few are the mean of
  several leaves: SpeechIO (26 test sets), GigaSpeechBench domain (12) and locale (6), ICNALE (11 regions),
  CORAAL (8 sites). Folding them keeps one corpus with many subsets from dominating the average.
- A **group** is a scenario label (read, conversation, ...). Group scores are reported for analysis only: the
  global score is the mean of all components, not of the groups.

## Components

Utterances and hours count scored utterances only (see [Exclusions](#exclusions)); the counts in [Special
processing](#special-processing) are of prepared utterances, before exclusions. "[S]" marks components with
special processing, described [below](#special-processing). The source column gives the corpus and split; the exact
files, Hugging Face revisions or archive names are in each `prepare.py` docstring.

### Open VN Mandarin (`zh`)

| group | component | units | source, split | utterances | hours | processing | license / access |
|---|---|---:|---|---:|---:|---|---|
| read | AISHELL-1 (`aishell1`) | 1 | OpenSLR SLR33, test | 7,176 | 10.03 | text normalized as in the lhotse recipe | Apache-2.0 |
|  | THCHS-30 (`thchs30`) | 1 | OpenSLR SLR18, test | 2,495 | 6.31 | text normalized as in the lhotse recipe | Apache-2.0 |
|  | FLEURS (`fleurs`) | 1 | google/fleurs, test (cmn_hans_cn) | 945 | 3.07 | as published | CC BY 4.0 |
| conversation | WenetSpeech TEST_NET (`wenetspeech-net`) | 1 | WenetSpeech 1.0 | 24,774 | 23.06 | 30 references corrected [S] | CC BY 4.0, non-commercial; password from the authors |
|  | WenetSpeech TEST_MEETING (`wenetspeech-meeting`) | 1 | WenetSpeech 1.0 | 8,370 | 15.18 | as published | CC BY 4.0, non-commercial; password from the authors |
|  | MagicData-RAMC (`magicdata-ramc`) | 1 | OpenSLR SLR123, test | 23,012 | 17.06 | official segments; event-only lines dropped, marks removed | CC BY-NC-ND 4.0 |
|  | AliMeeting near (`alimeeting-near`) | 1 | OpenSLR SLR119, Test | 16,358 | 12.46 | official intervals, headset | CC BY-SA 4.0 |
|  | AliMeeting far (`alimeeting-far`) | 1 | OpenSLR SLR119, Test | 16,358 | 12.46 | same intervals as near, channel 0 of the array | CC BY-SA 4.0 |
|  | AISHELL-4 (`aishell4`) | 1 | OpenSLR SLR111, test | 10,541 | 12.10 | channel 0; control marks removed; 31 empty intervals dropped | CC BY-SA 4.0 |
|  | AISHELL-5 Eval1 near (`aishell5-eval1-near`) | 1 | OpenSLR SLR159, Eval1 | 4,052 | 3.31 | headset; paired with far [S] | CC BY-SA 4.0 |
|  | AISHELL-5 Eval1 far (`aishell5-eval1-far`) | 1 | OpenSLR SLR159, Eval1 | 4,052 | 3.31 | channel DX01C01; paired with near [S] | CC BY-SA 4.0 |
| accent | Mandarin Heavy Accent (`mandarin-heavy-accent`) | 1 | MagicHub, all | 36,509 | 24.94 | official segments, speaker's own channel | personal, non-commercial; MagicHub account |
| domain-specific | SpeechIO (`speechio`) | 26 | yuekai/speechio_test, ZH00001-ZH00026 | 42,299 | 64.18 | as published | Apache-2.0 on the mirror |
|  | GigaSpeechBench domain (`gigaspeechbench-domain`) | 12 | speechcolab/GigaSpeechBench, 12 domain sets | 50,584 | 117.71 | official segment protocol; annotation marks removed | none stated |
| code-switching | CS-Dialogue (`cs-dialogue`) | 1 | BAAI/CS-Dialogue, test (short utterances) | 6,257 | 16.64 | event and unintelligible marks removed | CC BY-NC-SA 4.0; gated |
|  | TALCS (`talcs`) | 1 | TAL_CSASR (csukuangfj/tal_csasr), test | 15,000 | 23.62 | as published | TAL terms of use |
|  | ASCEND (`ascend`) | 1 | CAiRE/ASCEND, test | 1,304 | 0.92 | as published | CC BY-SA 4.0 |
| child & senior | ChildTalk (`childtalk-mandarin`) | 1 | yujie-ovo/ChildTalk, test, short utterances of the Mandarin group | 5,977 | 5.64 | structure tags removed | CC BY-NC-SA 4.0 |
|  | ChildMandarin (`childmandarin`) | 1 | BAAI/ChildMandarin, test | 4,152 | 4.06 | as published | CC BY-NC-SA 4.0; gated |
|  | SeniorTalk (`seniortalk`) | 1 | BAAI/SeniorTalk, test dialogues | 6,040 | 3.95 | the publisher's own sentence rules | CC BY-NC-SA 4.0; gated |
| **total** | 20 components | 56 | | **286,255** | **380.0** | | |


### Open VN English (`en`)

| group | component | units | source, split | utterances | hours | processing | license / access |
|---|---|---:|---|---:|---:|---|---|
| read | LibriSpeech test-clean (`librispeech-clean`) | 1 | hf-audio/open-asr-leaderboard | 2,620 | 5.40 | as published | CC BY 4.0 |
|  | LibriSpeech test-other (`librispeech-other`) | 1 | hf-audio/open-asr-leaderboard | 2,939 | 5.34 | as published | CC BY 4.0 |
|  | FLEURS (`fleurs`) | 1 | google/fleurs, test (en_us) | 647 | 1.77 | as published | CC BY 4.0 |
| conversation | Rev16 (`rev16`) | 1 | distil-whisper/rev16, whisper_subset (16 episodes) | 16 | 16.16 | long-form | none stated; evaluation only |
|  | AppTek Call-Center Dialogues (`apptek`) | 1 | apptek-com/apptek_callcenter_dialogues, diarization config | 873 | 151.07 | whole calls, interleaved reference [S] | CC BY-SA 4.0, evaluation and analysis only |
|  | EdAcc (`edacc`) | 1 | EdAcc v1.0 (Edinburgh DataShare), test | 40 | 17.52 | long-form, read passage cut [S] | CC BY-SA 4.0 |
|  | AMI IHM (`ami-ihm`) | 1 | edinburghcstr/ami, ihm test | 11,641 | 8.54 | segments present in both views | CC BY 4.0 |
|  | AMI SDM (`ami-sdm`) | 1 | edinburghcstr/ami, sdm test | 11,641 | 8.54 | segments present in both views | CC BY 4.0 |
|  | CHiME-6 close-talk (`chime6-close`) | 1 | OpenSLR SLR150, eval (S01, S21) | 9,308 | 5.21 | 1,127 of 11,027 official segments removed [S] | CC BY-SA 4.0 |
|  | MMCSG close (wearer) (`mmcsg-close`) | 1 | Meta MMCSG, eval | 3,234 | 5.14 | our segmentation [S] | MMCSG Dataset License Agreement |
|  | MMCSG far (partner) (`mmcsg-far`) | 1 | Meta MMCSG, eval | 3,150 | 4.54 | our segmentation [S] | MMCSG Dataset License Agreement |
| accent | AfriSpeech-Dialog general (`afrispeech-dialog-general`) | 1 | intronhealth/afrispeech-dialog, all general conversations | 29 | 4.93 | long-form [S] | CC BY-NC-SA 4.0 |
|  | Svarah (`svarah`) | 1 | ai4bharat/Svarah, test | 6,656 | 9.61 | as published (missing spaces after 5 commas added) | CC BY 4.0; gated |
|  | ICNALE SM (`icnale`) | 11 | ICNALE SM 2.1, all, 11 regions | 4,399 | 73.30 | audio and transcripts paired by file name | registration and terms of use |
|  | CORAAL (`coraal`) | 8 | bezzam/coraal, 8 sites | 271 | 160.94 | long-form | CC BY-NC-SA 4.0 |
|  | GigaSpeechBench locale (`gigaspeechbench-locale`) | 6 | speechcolab/GigaSpeechBench, 6 locale sets | 49,869 | 62.68 | official segment protocol; annotation marks removed | none stated |
| domain-specific | Earnings-21 (`earnings21`) | 1 | hf-audio/asr-leaderboard-longform | 44 | 39.26 | long-form | CC BY-SA 4.0 |
|  | NPTEL2020 pure (`nptel`) | 1 | AI4Bharat NPTEL2020, pure set | 998 | 2.17 | manually corrected text; 2 empty segments dropped | CC BY-SA 4.0 |
|  | AfriSpeech-Dialog medical (`afrispeech-dialog-medical`) | 1 | intronhealth/afrispeech-dialog, all medical conversations | 20 | 2.07 | long-form [S] | CC BY-NC-SA 4.0 |
|  | GigaSpeechBench domain (`gigaspeechbench-domain`) | 12 | speechcolab/GigaSpeechBench, 12 domain sets | 71,135 | 126.76 | official segment protocol; annotation marks removed | none stated |
| leaderboard-aligned | AMI-Cleaned (`ami-cleaned`) | 1 | hf-audio/open-asr-leaderboard | 7,719 | 7.98 | as published | CC BY 4.0 |
|  | Earnings-22 Cleaned-AA (`earnings22-cleaned-aa`) | 1 | ArtificialAnalysis/Earnings22-Cleaned-AA | 6 | 1.92 | chunks joined into 6 calls [S] | Apache-2.0 (original CC BY-SA 4.0) |
|  | GigaSpeech-Cleaned (`gigaspeech-cleaned`) | 1 | hf-audio/open-asr-leaderboard | 18,760 | 35.14 | as published | Apache-2.0 |
|  | SPGISpeech (`spgispeech`) | 1 | hf-audio/open-asr-leaderboard | 39,341 | 100.00 | as published | Kensho user agreement |
|  | Monsoon en-IN (`monsoonasr-en-in`) | 1 | VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN, test | 2,102 | 5.62 | as published | CC BY 4.0 |
|  | VoxPopuli-Cleaned-AA (`voxpopuli-cleaned-aa`) | 1 | hf-audio/open-asr-leaderboard | 628 | 1.98 | as published | CC0 |
|  | URGENT 2024 noisy (`urgent2024-noisy`) | 1 | urgent-challenge/urgent2024_official, test_nonblind noisy | 1,000 | 1.92 | bracket characters removed (as the leaderboard) | CC BY-NC-SA 4.0 |
| **total** | 27 components | 60 | | **249,086** | **865.6** | | |

## Metrics

The error rate of a leaf is

    e = 100 · (S + D + I) / N

with substitutions S, deletions D and insertions I counted over all scored utterances of the leaf together (a
corpus-level rate, not a mean of per-utterance rates), and N the number of reference tokens.

- **English: WER.** A token is a word after normalization. Alignment merges compound words, so `white paper` and
  `whitepaper` count as 0 errors (kaldialign `edit_distance(merge_compounds=True)`, the same as the Open ASR
  Leaderboard).
- **Mandarin: MER (mixed error rate).** A token is one Chinese character or one run of Latin letters / digits, so
  code-switched speech is scored by Chinese characters and English words together. On text without Latin words this
  is the character error rate (CER). Plain Levenshtein alignment, no compound merging.

**Aggregation.** component = mean of its leaves; group = mean of its components; global score = mean of **all**
components (20 for Mandarin, 27 for English). Every mean is unweighted and every level is rounded to 2 decimals
before it is averaged further, as in the published tables.

### Text normalization

Applied identically to references and model outputs at scoring time; adapters return raw text.

| step | English | Mandarin |
|---|---|---|
| bracket guard | an unbalanced bracket, or a bracketed span longer than 10 words, loses only the bracket character; short annotations such as `[noise]` are removed as usual | same |
| normalizer | Whisper `EnglishTextNormalizer` as used by the Open ASR Leaderboard in September 2025 (spelling variants, numbers to digits, fillers, punctuation) | Fun-ASR mixed Chinese/English normalization: Latin segments through the Whisper normalizer; Chinese segments text normalization then inverse normalization, so `2024` and `二零二四` match; traditional to simplified |
| tokens | words | NFKC, lower case, punctuation dropped, one token per Chinese character, one per run of Latin letters/digits |

The bracket guard exists because long recordings are scored as one string: without it, a single unclosed `(` in a
model's output makes the Whisper regexes delete everything up to the next `)`, possibly hours of text.

The English normalizer is deliberately frozen: the leaderboard's later versions (2026-04 onwards) added a filler-word
table and acronym / name tables that lower WER by about 0.4 on conversational sets. The third-party code is in
`bench/langs/vendor/` with its licenses.

### Exclusions

- Utterances whose normalized reference is empty (for example a reference that is only `um`) are not scored:
  3,742 in English, 11 in Mandarin.
- Audio shorter than 50 ms is neither decoded nor scored: 2 utterances, both in CHiME-6.

### Long-form audio

Recordings longer than the recipe's chunk length (`chunk_length_s`, 30 s by default; some recipes use the value that
suits the model, e.g. 20 s for Paraformer-zh and SenseVoiceSmall) are cut at the lowest-energy 20 ms frame in the
last 40 % of each window (18–30 s for 30 s chunks), decoded chunk by chunk, and the joined transcript is scored as
one utterance. Shorter recordings are decoded whole.

## Special processing

Most components are used as published. The following are built or cleaned by us, so their scores are not directly
comparable with numbers reported under the publishers' own protocols.

- **AppTek Call-Center Dialogues** (English, conversation; 873 calls, 151.1 h). Each call is decoded as one long
  recording (the published mono mix of both speakers). The reference interleaves both speakers' words in time
  order: the words are the published ones, their order comes from word timestamps obtained by forced alignment with
  Qwen3-ForcedAligner-0.6B on each speaker's own channel (`word_order.jsonl` holds only the indices). Half-word marks
  `~` are removed as in the publisher's `score.py`; its word mappings are not used. The publisher's protocol scores
  each channel separately after Silero VAD segmentation.
- **MMCSG** (English, conversation; close 3,398 / far 3,264 prepared segments). There is no official segmentation, only word
  timestamps. Segments are built per speaker: words are joined while the gap is at most 1.0 s, segments over 30 s are
  split at their largest gap, 0.15 s margins on both sides, segments shorter than 0.1 s dropped. Audio is microphone
  0 of the 7-channel glasses, 48 to 16 kHz. *close* is the glasses wearer, *far* the conversation partner (different
  sentences). Both speakers are on the same audio, so a segment can contain an interjection by the other person that
  its reference does not have.
- **EdAcc** (English, accent; 40 recordings, 17.5 h). Whole recordings of the v1.0 release. The read passage at the
  start of each recording, marked as not scored in the v1.0 protocol, is cut off after its last segment; the
  remaining stm segments are joined in time order (Kaldi special marks removed) and decoded as long-form audio. The
  official protocol is segment-level.
- **AfriSpeech-Dialog** (English; general 29 / medical 20 conversations). There is no official test split; all 49
  conversations are used and split by domain into two components (general under accent, medical under
  domain-specific). Each conversation is decoded as one recording; speaker labels and timestamps are removed from the
  reference, words are not changed.
- **CHiME-6 close-talk** (English, conversation; 9,900 prepared segments). Official segments and times of sessions S01 and S21,
  each speaker's own close-talk microphone (both channels averaged). Of the 11,027 official segments, 1,069 have no
  word outside brackets (e.g. only `[laughs]`) and 70 belong to speaker P48 after 8,400 s in S21, where that
  microphone drops out (−89.5 dB; 12 segments are in both sets).
- **AISHELL-5 Eval1** (Mandarin, conversation; 4,052 utterances in each of near / far). 18 in-car sessions. Far field
  is channel DX01C01, near field each speaker's headset. Far and near intervals are paired one to one on (session,
  speaker, start and end to 3 decimals, text); 62 unpaired intervals are not used. Both components therefore have
  exactly the same sentences, and their difference is the far-field cost.
- **WenetSpeech TEST_NET** (Mandarin, conversation; 24,774 segments). 30 references, in three runs of consecutive
  segments whose official texts are shifted by one line, are replaced with the corrections published in the
  WenetSpeech issue tracker (wenet-e2e/WenetSpeech#63; `text_patches.jsonl`). TEST_MEETING is unchanged.
- **Earnings-22 Cleaned-AA** (English, leaderboard-aligned; 6 calls, 1.92 h). References are Artificial Analysis's
  corrected full-call transcripts; the 341 published chunks are concatenated back into the six calls and decoded as
  long-form audio, not at the publisher's chunk boundaries.

Smaller cleaning steps (annotation marks, event-only or empty segments, channel choice) are given in the table above
and in full in each `prepare.py` docstring.

## Versions and fingerprints

Every leaf is pinned in the benchmark yaml by its number of utterances, total audio seconds, a sha256 of the
reference texts and a sha256 of the decoded 16-bit samples. `python -m bench verify --benchmark <zh|en> --data <root>
[--audio]` checks prepared data against them before scoring; a few corpora whose audio passes through resampling or
decoding libraries that can change by a sample between versions only warn on an audio mismatch
(`audio_tool_dependent` in the yaml). Any change to a leaf, a rule or a normalizer makes a new benchmark version;
scores from different versions are not comparable.

## Access

Most corpora are free downloads. These need an account, an accepted agreement or a request first: ChildMandarin,
SeniorTalk, CS-Dialogue and Svarah (gated on Hugging Face), WenetSpeech (password from the authors), ICNALE
(registration), MMCSG (Meta's license agreement), Mandarin Heavy Accent (MagicHub account), and the GigaSpeech (registration) and SPGISpeech (Kensho
user agreement) parts of the Open ASR Leaderboard sets. Several corpora are non-commercial; follow each corpus's terms.
