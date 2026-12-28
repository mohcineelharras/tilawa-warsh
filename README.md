# tilawa-warsh

Offline browser **Warsh 'an Nafi' (*tariq al-Azraq* — ورش عن نافع من طريق الأزرق)** Quran voice recognition training pipeline, deterministic 6,214-ayah phoneme reference index, and INT8 ONNX exporter — drop-in compatible with [`@tilawa/core`](https://github.com/yazinsai/tilawa).

## Why a Dedicated Warsh Model?

Running a Hafs 'an 'Asim acoustic model on Moroccan / Maghrebi Warsh recitation fails systematically across six verified axes:

| Warsh 'an Nafi' (*Azraq*) Axis | Encoding in `tilawa-warsh-v1-48` | Verified Count in `ref-warsh-v1-48.json` |
|---|---|---|
| **Verse Numbering (Madani II)** | Exact **6,214** ayahs across **114** surahs (vs. 6,236 Kufi) | **6,214** ayahs / **77,427** words / **510,570** tokens (**0** OOV) |
| ***Taqlil / Imalah Sughra*** (*dhawat al-ya' & ra'*) | Dedicated token `ɛ` (ID `45`) | **1,907** tokens across **1,890** words |
| ***Imalah Kubra*** (*Surah Ta-Ha* 20:1 `طه`) | Dedicated token `ē` (ID `46`) | **1** canonical occurrence |
| ***Tashil*** of second hamzah (e.g. 2:5, 41:44) | Dedicated token `ʔ` (ID `47`) | **2** canonical occurrences |
| ***Naql*** (*naql harakat al-hamzah*, e.g. `2:10 اِ۬لَارْضِ`) | Elided glottal stop `ء`, vowel transferred to preceding sakin | **2,701** words |
| ***Madd al-Badal*** (`ءَامَنُوا`, `ءَاتَيْنَا`) | Explicit long vowel after `ء` | **1,405** words |
| ***Silat Mim al-Jam'*** (`عَلَيْهِمُۥٓ`) | Explicit `مū` lengthening | **888** words |
| ***Taghliz al-Lam*** (`اَ۬لصَّلَوٰةَ`, `طَلَٰقَ`, `ظَلَمُوا`) | Heavy lam `ɫ` | **6,709** `ɫ` tokens (**2,442** words) |
| ***Tarqiq al-Ra'*** (preceded by kasra / quiescent ya') | Light `ر` vs. heavy `ʀ` | **7,070** `ر` / **6,413** `ʀ` (**1,591** tarqiq words) |

### Alphabet Compatibility (`tilawa-warsh-v1-48`)
- **ID `0`**: CTC blank
- **IDs `1..44`**: Exact `tilawa-hafs-v6-45` symbol table (`ءهعحغخقكجشيضلɫرʀنمتدطسزصثذظفبوŋɱaiuāīū§QTBJD`) — enabling direct 1-to-1 warm-start transfer from a Tilawa v6 Hafs checkpoint via `WarshCTCEncoder.init_from_hafs_45_head()`.
- **IDs `45..47`**: Warsh-specific symbols `ɛ` (*taqlil*), `ē` (*imalah kubra*), `ʔ` (*tashil*).

## ONNX Tensor Contract (`@tilawa/core` v6 streaming graph)

The production Warsh model is a warm-started Tilawa v6 Lite streaming Zipformer2 (23.35M params), not the CPU smoke Conformer. Tensor names match `@tilawa/core` 3.0; `stream_phonemes` is 48-class.

EveryAyah numbering is reciter-specific: Ibrahim Al-Dosary and Yassin Al-Jazaery are Kufi-indexed, while Abdul Basit Warsh is Madani-II indexed, with Kufi splits retained in Ash-Shu'ara 26:210 and Al-Mulk 67:9.

| Tensor | Name | Dtype | Shape | Notes |
|---|---|---|---|---|
| Input | `fbank` | `float32` | `[1, 45, 80]` | 16 kHz Kaldi log-Mel, 320 ms commit + 13-frame streaming pad |
| Input | `state_in_0` … `state_in_79` | mixed | Zipformer2 caches | Same layout as `tilawa-v6-lite-int8@2` |
| Output | `stream_phonemes` | `float32` | `[1, 8, 48]` | 40 ms log-softmax over `tilawa-warsh-v1-48` |
| Output | `vad_probs` / `prosody_holds` / `signal_quality` | `float32` | v6 heads | Copied from the Hafs v6 encoder |
| Output | `state_out_0` … `state_out_79` | mixed | updated caches | Recurrent streaming state |

Stock `@tilawa/core` 3.0 still hard-codes the Hafs 45-token inventory, so loading this graph requires a Warsh inventory/reference update in the SDK.

## Quickstart (CPU — Zero GPU Required)

```bash
uv venv .venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch numpy onnx onnxruntime pytest
uv pip install -e . --no-deps

# 1. Inspect speaker-disjoint Warsh audio manifests (18,528 EveryAyah + 1,381 MP3Quran records)
python scripts/prepare_warsh_data.py --dry-run

# 2. Run end-to-end CPU CTC smoke training (<5s on 10 GB RAM CPU)
python -m tilawa_warsh.train --local-smoke --out /tmp/warsh-smoke

# 3. Export FP32 + INT8 dynamically quantized ONNX + SHA-256 manifest + ORT parity check
python -m tilawa_warsh.export_onnx --ckpt /tmp/warsh-smoke/ckpt.pt --out /tmp/warsh-smoke/onnx

# 4. Run full test suite (alphabet, canonical Warsh phonology, 6,214-ayah index, fbank, causality, ONNX parity)
pytest -v

# 5. Real Warsh fine-tune from the public Tilawa v6 Hafs checkpoint
curl -L -o /tmp/tilawa-v6-lite-fp32-2.pt https://github.com/yazinsai/tilawa/releases/download/models-v6-checkpoints/tilawa-v6-lite-fp32-2.pt
python scripts/download_warsh_audio.py --out audio_cache
python scripts/build_warsh_splits.py
python -m tilawa_warsh.finetune --hafs-ckpt /tmp/tilawa-v6-lite-fp32-2.pt --out runs/warsh-v1
python -m tilawa_warsh.eval_warsh --ckpt runs/warsh-v1/best.pt --out runs/warsh-v1/eval.json
python -m tilawa_warsh.export_v6_onnx --ckpt runs/warsh-v1/best.pt --out models
```

Measured held-out results for the delivered checkpoint are in `EVAL_REPORT.md` and `MODEL_CARD.md`. The INT8 graph is `models/tilawa-warsh-v1-int8.onnx`.


## One-Command Modal GPU Training

Adapted from [`yazinsai/tilawa/modal/v2_student_train.py`](https://github.com/yazinsai/tilawa/blob/main/modal/v2_student_train.py):

```bash
# Dry-run locally without a Modal token:
python modal/warsh_student_train.py --dry-run

# Authenticate once with Modal:
pip install modal && modal setup

# Fast GPU verification (<$0.10):
modal run modal/warsh_student_train.py --stage smoke

# Fast-track transfer-learning MVP on 1x A100 (~$15-$25):
modal run modal/warsh_student_train.py --stage mvp --gpu A100 --init-from-hafs

# Deploy persistent training & auto-export app:
modal deploy modal/warsh_student_train.py
```

## Browser Integration (`@tilawa/core`)

Once the trained `tilawa-warsh-int8.onnx` (~24 MB) and `data/ref-warsh-v1-48.json` are published to a CORS-enabled host (e.g. Hugging Face Hub), swap `assetBase` in `createTilawa`:

```js
import { createTilawa } from "@tilawa/core/web";

const tilawa = await createTilawa({
  assetBase: "https://huggingface.co/mohcineelharras/tilawa-warsh-v1/resolve/main/",
  telemetry: false,
});
```

## Primary Sources & Licensing

- **Code & Pipeline:** MIT License (`LICENSE`).
- **Warsh Reference Text:** Built deterministically from KFGQPC Warsh v10 (`warshData_v10.json`, 6,214 Madani-II ayahs, 114 surahs) and verified Kufi ↔ Madani-II alignment.
- **Audio Corpus Catalog:** `data/warsh_sources.json` (300–400+ hours across EveryAyah, MP3Quran `rewaya=2`, and Hugging Face Warsh datasets) with strict speaker-disjoint train/val/test splits.
