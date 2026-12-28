# Tilawa Warsh v1 evaluation report

This report covers the real CPU fine-tune of a Warsh 'an Nafi' (*tariq al-Azraq*) streaming CTC model in `mohcineelharras/tilawa-warsh`. Numbers below are measured on this VM. They are not smoke-test results.

## Hardware and software

| Item | Measured value |
|---|---|
| OS | Ubuntu Linux, x86_64 KVM guest |
| CPU | 4× Intel Xeon, 1 thread/core, AVX-512 |
| GPU | none (`nvidia-smi` not present; PyTorch CPU build) |
| RAM | 15 GiB visible to the guest |
| Disk | 254 GB volume, ~224 GB free during evaluation |
| Python | 3.12.3 |
| PyTorch | 2.16.0+cpu |
| ONNX Runtime | 1.32.0 |
| ffmpeg | 6.1.1 |

Training and evaluation ran entirely on CPU.

## Architecture decision

The production graph is Tilawa v6 Lite: a causal streaming Zipformer2 (`chunk=16`, `left=128`, `right=0`) with 23,352,652 parameters after the CTC head is expanded from 45 to 48 classes.

Decision: **fine-tune the public Hafs v6 Lite encoder**, rather than train Zipformer2 from scratch.

Reasons:

1. Yazin Alirhayim's Hafs v6 Lite checkpoint is public: `tilawa-v6-lite-fp32-2.pt` from `yazinsai/tilawa` release `models-v6-checkpoints`.
2. Hafs and Warsh share the same acoustic front-end and almost all of the Tilawa phoneme inventory. `tilawa-warsh-v1-48` keeps Hafs IDs 0–44 and adds `ɛ`, `ē`, and `ʔ`.
3. Warm-start copied 687 tensors exactly and adapted 2 CTC tensors (`head_stream_phonemes.weight/bias`) by copying classes 0–44 and leaving 45–47 freshly initialized.
4. This VM has 4 CPU cores and no GPU. A from-scratch Zipformer2 train would not reach a usable Quran tracker in the available runtime. Transfer learning is the path that can produce a reliable Warsh student here.

The earlier repository Conformer remains only as a CPU smoke path. The delivered model is the v6 streaming graph.

## Corpus and alignment

Speaker-disjoint EveryAyah Warsh splits:

| Split | Reciter | Clips kept | Hours | Numbering used for files |
|---|---|---:|---:|---|
| train | Ibrahim Al-Dosary | 6,176 | 37.239 | Kufi filenames, mapped to Madani-II |
| val | Yassin Al-Jazaery | 6,176 | 28.112 | Kufi filenames, mapped to Madani-II |
| test | Abdul Basit | 6,211 | 34.383 | Madani-II filenames, with two verified Kufi splits |

Training used clips of 0.4–30 s: **4,822 clips / 19.753 hours**. Validation monitoring used the Jazaery clips that also fall in that duration window.

Alignment findings, verified by file existence and by decoding the audio:

- Dosary and Jazaery EveryAyah Warsh folders are Kufi-indexed. Example: Dosary `001002.mp3` is Warsh Fatiha 1:1.
- Abdul Basit EveryAyah Warsh is **Madani-II indexed**. `001001.mp3` is Warsh 1:1 (`الحمد لله رب العالمين`), `002285.mp3` exists, and `002286.mp3` returns HTTP 404.
- Two Abdul Basit surahs keep Kufi splits:
  - Ash-Shu'ara: 227 files. Warsh 26:210 is split across `026210` + `026211`. Warsh 26:211–226 map to files `026212`–`026227`.
  - Al-Mulk: 30 files. `067009` contains Warsh 67:9+67:10. Warsh 67:11–31 map to files `067010`–`067030`.
- Those three non-1:1 Warsh ayahs are excluded from the test split.
- An earlier test pass that treated Abdul Basit as Kufi-indexed produced invalid PER/retrieval scores. Those scores are discarded. The numbers in this report use the corrected mapping.

The original catalog warning that every EveryAyah Warsh folder is Kufi-indexed was true for Dosary and Jazaery and false for Abdul Basit.

## Training

| Setting | Value |
|---|---|
| Init | Hafs v6 Lite FP32 checkpoint |
| Trainable | full 23.35M parameters |
| Optimizer | AdamW, lr 1.5e-4, min lr 1.5e-5, cosine decay, 5% warmup |
| Batch | 2 |
| Epochs | 3 |
| Augmentation | SpecAugment time/freq masks + gain jitter |
| Grad clip | 5.0 |
| Wall time | 28,174 s = **7.826 hours** |
| Best checkpoint | epoch 3, monitor val PER **7.816%** on 80 Jazaery clips |

Monitor validation during training:

| Epoch | Train CTC loss | Monitor val PER | Monitor val token error |
|---|---:|---:|---:|
| 1 | 0.6320 | 8.994% | 8.879% |
| 2 | 0.4566 | 8.491% | 7.971% |
| 3 | 0.4132 | 7.816% | 7.336% |

## Held-out PyTorch results

Evaluation used a seeded random sample of each split, then dropped clips outside 0.4–30 s. Retrieval ranks the hypothesis against all 6,214 Madani-II Warsh ayahs in `data/ref-warsh-v1-48.json`.

| Split | Utts | Hours | PER | Token error | Top-1 ayah | Top-5 ayah |
|---|---:|---:|---:|---:|---:|---:|
| Val, Yassin Al-Jazaery, offline | 352 | 1.174 | **9.523%** | 8.755% | **94.886%** | **97.443%** |
| Test, Abdul Basit, offline | 339 | 1.320 | **4.529%** | 4.424% | **96.165%** | **98.820%** |
| Val, streaming | 49 | 0.187 | 15.899% | 13.064% | 87.755% | 91.837% |
| Test, streaming | 51 | 0.235 | 6.227% | 6.460% | 96.078% | 100.000% |

The held-out Abdul Basit reciter is unseen in training. After the numbering correction, test PER is lower than validation PER. Jazaery is a harder validation voice for this checkpoint, and some Jazaery files include extra opening audio.

## INT8 ONNX results

| Artifact | Bytes | Notes |
|---|---:|---|
| `tilawa-warsh-v1-fp32.onnx` | 93,255,781 | streaming graph, 81 inputs / 84 outputs |
| `tilawa-warsh-v1-int8.onnx` | 25,730,973 | dynamic INT8 MatMul quantization |

ONNX contract:

- Inputs: `fbank` `[1,45,80]` plus `state_in_0` … `state_in_79`
- Outputs: `stream_phonemes` `[1,8,48]`, `vad_probs`, `prosody_holds`, `signal_quality`, `state_out_0` … `state_out_79`
- PyTorch vs FP32 ONNX max abs diff on a dummy chunk: `7.629e-06`
- FP32 vs INT8 top-1 frame agreement on that dummy chunk: `1.0`

Real Warsh audio parity, streaming decode:

| Check | Result |
|---|---|
| 5 clips, PyTorch vs FP32 vs INT8 hypotheses | identical, pairwise PER 0.0 |
| INT8 real-time factor on those 5 clips | 0.0317 |
| INT8 held-out Abdul Basit, 80 clips / 0.303 h | PER **4.992%**, Top-1 **100%**, Top-5 **100%**, RTF **0.0315** |

The INT8 graph is faster than real time on this 4-core CPU. Browser WASM will be slower than native ONNX Runtime; RTF here is the native CPU measurement.

## Warsh vs Hafs divergence

These slices come from `data/warsh_eval_benchmark.json` and were scored on held-out Abdul Basit audio. Long clips above 30 s were skipped, so each slice is smaller than the source sample.

| Slice | Warsh model PER | Warsh Top-1 / mark recall | Hafs v6 baseline PER | Hafs mark recall |
|---|---:|---|---:|---:|
| Farsh minimal pairs | 4.804% (35 utts) | mark recall 33.3% on 6 marked ayahs | 18.185% (20 utts) | 0% |
| Taqlil / imalah | 4.721% (32) | `ɛ` recall **37.0%** on 27 ayahs | 14.116% (20) | 0% |
| Naql | 4.208% (22) | mark recall 62.5% on 8 ayahs | 17.624% (20) | 0% |
| Silat mim al-jam' | 3.248% (13) | mark recall 25.0% on 4 ayahs | 15.063% (13) | 0% |
| Madd al-badal | 3.811% (15) | mark recall 25.0% on 4 ayahs | 20.641% (15) | 0% |
| Madani-II boundaries | 7.580% (80) | Top-1 **96.25%** | 21.478% (80) | Top-1 96.25% |

Hafs baseline on the same held-out test sample: **174 clips, PER 17.950%, Top-1 95.402%, Top-5 98.276%**. Ayah retrieval can still succeed when the phoneme string is only approximately right, which is why Hafs Top-1 stays high while Hafs PER and Warsh-mark recall are clearly worse.

Signature checks that did succeed:

- Warsh 1:3 `مَلِكِ` decoded as `مaلiكiيaومiددīنi` (PER 5.88%). The Hafs baseline decoded `وaمaلiكiيaومiدīن`.
- Warsh 2:10 naql decoded with PER 0.0 on the Abdul Basit clip.

Signature checks that remain weak:

- Taqlil `ɛ` is often written as `a` or `ā`. Example: val 2:52 reference contains `مūسɛ`, hypothesis `مūسa`.
- Tashil `ʔ` was missed on the sampled 2:5 clip.

## Tests

`pytest -v`: **21 passed**.

## Compatibility

Tensor names match `@tilawa/core` v6 streaming inference. The last dimension of `stream_phonemes` is 48, not 45. Stock `@tilawa/core` 3.0 still hard-codes the Hafs 45-token inventory, so the SDK inventory and Warsh reference index must be updated before this graph is a drop-in browser model.

## Limitations and next steps

- Only three EveryAyah reciters were used. MP3Quran Warsh surah audio was catalogued and not trained.
- Training saw 19.753 hours, 3 epochs, CPU only. More reciters and more epochs should help Jazaery streaming PER and taqlil recall.
- Clips longer than 30 s were excluded from train and eval.
- `ɛ` / `ʔ` recall is not yet reliable enough to treat every Warsh fine phonetic mark as solved. Ayah tracking is already strong; exact Warsh phoneme transcription is better than the Hafs baseline and still incomplete on taqlil and tashil.
- Abdul Basit Ash-Shu'ara 26:210 and Al-Mulk 67:9–10 are excluded because those files are not 1:1 with Madani-II ayahs.
- The INT8 model is 25.73 MB and is committed. The FP32 ONNX is 93.26 MB and is kept as a run artifact rather than a git blob.

A GPU fine-tune on the full multi-reciter Warsh catalog, with explicit taqlil/tashil sampling, is the next accuracy step.
