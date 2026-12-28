# Model card: tilawa-warsh-v1

## Model

| Field | Value |
|---|---|
| Name | `tilawa-warsh-v1` |
| Riwayah | Warsh 'an Nafi', tariq al-Azraq |
| Task | Offline / streaming Quran phoneme CTC and ayah tracking |
| Architecture | Tilawa v6 Lite streaming Zipformer2, `c16/l128/r0` |
| Parameters | 23,352,652 |
| Inventory | `tilawa-warsh-v1-48` (Hafs v6 IDs 0–44 + `ɛ` `ē` `ʔ`) |
| Sample rate | 16 kHz mono |
| Features | 80-bin Kaldi log-Mel fbank |
| Init | Fine-tuned from public Hafs `tilawa-v6-lite-fp32-2.pt` |
| Export | FP32 ONNX and dynamic INT8 ONNX |

## Intended use

Track and transcribe Warsh recitation in a Tilawa-style streaming pipeline. The graph uses the same tensor names as Tilawa v6:

- input `fbank` `[1, 45, 80]` and `state_in_0..79`
- output `stream_phonemes` `[1, 8, 48]`, `vad_probs`, `prosody_holds`, `signal_quality`, `state_out_0..79`

`@tilawa/core` 3.0 still expects the 45-token Hafs inventory. This model needs a Warsh inventory and `data/ref-warsh-v1-48.json` before it can be loaded by that SDK.

## Training data

- Train: EveryAyah Ibrahim Al-Dosary Warsh, 4,822 clips / 19.753 h after the 30 s cap
- Validation: EveryAyah Yassin Al-Jazaery Warsh
- Test: EveryAyah Abdul Basit Warsh, Madani-II aligned
- Labels: KFGQPC Warsh v10 phonemes from `data/ref-warsh-v1-48.json` (6,214 Madani-II ayahs, 0 OOV)

Dosary and Jazaery files are Kufi-indexed. Abdul Basit files are Madani-II indexed, except the verified Kufi splits in Ash-Shu'ara 26:210 and Al-Mulk 67:9.

## Evaluation summary

Held-out Abdul Basit, PyTorch offline, 339 clips:

- PER 4.529%
- Top-1 ayah accuracy 96.165%
- Top-5 ayah accuracy 98.820%

Held-out Abdul Basit, INT8 ONNX streaming, 80 clips:

- PER 4.992%
- Top-1 / Top-5 100% / 100%
- RTF 0.0315 on native CPU ONNX Runtime

Hafs v6 baseline on held-out Warsh audio: PER 17.950%.

See `EVAL_REPORT.md` for hardware, slice scores, ONNX parity, and limitations.

## Files

| File | Role |
|---|---|
| `models/tilawa-warsh-v1-int8.onnx` | Delivered INT8 model, 25,730,973 bytes |
| `models/tilawa-warsh-v1-fp32.onnx` | FP32 export, 93,255,781 bytes, artifact only |
| `models/manifest.json` | Tensor contract, hashes, dummy-chunk parity |
| `data/ref-warsh-v1-48.json` | 6,214-ayah Warsh phoneme index |

## Limitations

- Three reciters only; no MP3Quran training in this run.
- Taqlil `ɛ` recall on the held-out taqlil slice is 37%. Tashil `ʔ` is not yet reliable.
- Streaming validation PER is higher than offline PER.
- Clips longer than 30 seconds were not trained or scored.
- This is a CPU fine-tune. More GPU hours and more Warsh reciters are the direct path to higher mark recall.

## License and sources

- Code: MIT
- Warm-start weights: Tilawa v6 Hafs checkpoint, used only to initialize the Warsh encoder
- Vendored Zipformer2 modules: Apache-2.0 icefall / Tilawa clean-room fallback, see `NOTICE.md`
- Audio: EveryAyah public Quran recitation files; do not redistribute raw audio without checking reciter terms
