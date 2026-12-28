"""
Comprehensive real unit & end-to-end integration tests for tilawa-warsh.
Zero fake stubs — tests actual KFGQPC Warsh v10 data, Kaldi fbank, PyTorch CTC
training, FP32/INT8 ONNX export, onnxruntime inference parity, and Modal dry-run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tilawa_warsh.alphabet import (
    BLANK_ID,
    TILAWA_HAFS_V6_45_TOKENS,
    TILAWA_WARSH_V1_48_TOKENS,
    VOCAB_SIZE,
    decode_phonemes,
    encode_phonemes,
    warsh_g2p,
)
from tilawa_warsh.dataset import (
    DEFAULT_DATA_DIR,
    DEFAULT_EVERYAYAH_MANIFEST,
    DEFAULT_REF_PATH,
    load_jsonl_manifest,
    load_warsh_reference_index,
    validate_speaker_disjoint,
)
from tilawa_warsh.export_onnx import export_checkpoint_to_onnx
from tilawa_warsh.fbank import FbankConfig, extract_fbank
from tilawa_warsh.model import ModelConfig, WarshCTCEncoder
from tilawa_warsh.train import run_eval_benchmark, run_local_smoke

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWarshAlphabetAndG2P:
    def test_vocab_size_and_hafs_prefix_compatibility(self) -> None:
        assert VOCAB_SIZE == 48
        assert len(TILAWA_WARSH_V1_48_TOKENS) == 47
        assert TILAWA_WARSH_V1_48_TOKENS.startswith(TILAWA_HAFS_V6_45_TOKENS)
        assert TILAWA_WARSH_V1_48_TOKENS[-3:] == "ɛēʔ"
        assert len(set(TILAWA_WARSH_V1_48_TOKENS)) == 47

    def test_encode_decode_and_ctc_collapse(self) -> None:
        sample = "مَلِكِ"
        ph, _ = warsh_g2p(sample)
        ids = encode_phonemes(ph)
        assert decode_phonemes(ids) == ph
        # Simulate CTC emission with repeats and blanks
        ctc_seq = [BLANK_ID, ids[0], ids[0], BLANK_ID, ids[1], ids[1], ids[1], BLANK_ID] + ids[2:]
        assert decode_phonemes(ctc_seq, collapse_ctc=True) == ph

    def test_canonical_warsh_naql(self) -> None:
        # Al-Baqarah 2:10 (Madani-II): فِے اِ۬لَارْضِ -> naql removes glottal stop ء
        ph, words = warsh_g2p("فِے اِ۬لَارْضِ")
        assert "ء" not in ph
        assert any("naql" in w.phenomena for w in words)

    def test_canonical_warsh_taqlil_and_imalah(self) -> None:
        # Ad-Duha 93:1 & 93:2 -> taqlil ɛ
        ph1, w1 = warsh_g2p("وَالضُّح۪ىٰ")
        ph2, w2 = warsh_g2p("وَالَيْلِ إِذَا سَج۪ىٰ")
        assert "ɛ" in ph1 and any("taqlil" in w.phenomena for w in w1)
        assert "ɛ" in ph2 and any("taqlil" in w.phenomena for w in w2)
        # Raw lexical taqlil on Musa
        ph_musa, _ = warsh_g2p("مُوسَىٰ")
        assert "ɛ" in ph_musa
        # Ta-Ha 20:1 -> sole Imalah Kubra ē in Warsh Azraq
        ph_taha, w_taha = warsh_g2p("طه", surah=20, ayah=1)
        assert "ē" in ph_taha
        assert any("imalah_kubra" in w.phenomena for w in w_taha)

    def test_canonical_warsh_madd_badal(self) -> None:
        ph, words = warsh_g2p("ءَامَنُواْ")
        assert "ءā" in ph
        assert any("madd_badal" in w.phenomena for w in words)

    def test_canonical_warsh_silat_mim_al_jam(self) -> None:
        ph, words = warsh_g2p("عَلَيْهِمُۥٓ")
        assert "مū" in ph
        assert any("silat_mim_al_jam" in w.phenomena for w in words)

    def test_canonical_warsh_taghliz_al_lam(self) -> None:
        ph, words = warsh_g2p("وَيُقِيمُونَ اَ۬لصَّلَوٰةَ")
        assert "ɫ" in ph
        assert any("taghliz_lam" in w.phenomena for w in words)

    def test_canonical_warsh_tashil(self) -> None:
        ph, words = warsh_g2p("ءَآنذَرْتَهُمُۥٓ")
        assert "ʔ" in ph
        assert any("tashil" in w.phenomena for w in words)

    def test_canonical_warsh_farsh_maliki_and_yukadhdhibun(self) -> None:
        # 1:3 Madani-II (1:4 Kufi): مَلِكِ (short 'a', NOT long 'ā' as in Hafs مَالِكِ)
        ph_maliki, _ = warsh_g2p("مَلِكِ يَوْمِ اِ۬لدِّينِ")
        assert ph_maliki.startswith("مaلiكi")
        # 2:9 Madani-II (2:10 Kufi): يُكَذِّبُونَ (geminated ذّ)
        ph_yukadh, _ = warsh_g2p("يُكَذِّبُونَ")
        assert "ذذ" in ph_yukadh


class TestWarshReferenceIndexAndManifests:
    def test_ref_warsh_v1_48_complete_and_zero_oov(self) -> None:
        assert DEFAULT_REF_PATH.exists(), "Run scripts/build_warsh_index.py first"
        ref = load_warsh_reference_index(DEFAULT_REF_PATH)
        assert ref["stats"]["surahs"] == 114
        assert ref["stats"]["ayahs"] == 6214
        assert ref["stats"]["oov_tokens"] == 0
        assert len(ref["ayahs"]) == 6214
        # Spot-check every ayah has valid non-empty token IDs in 1..47
        for entry in ref["ayahs"]:
            tids = entry["token_ids"]
            assert len(tids) > 0
            assert min(tids) >= 1 and max(tids) < VOCAB_SIZE

    def test_manifests_speaker_disjoint_and_counts(self) -> None:
        mdir = DEFAULT_DATA_DIR / "manifests"
        tr = load_jsonl_manifest(mdir / "mp3quran_warsh_train.jsonl")
        va = load_jsonl_manifest(mdir / "mp3quran_warsh_val.jsonl")
        te = load_jsonl_manifest(mdir / "mp3quran_warsh_test.jsonl")
        ea = load_jsonl_manifest(DEFAULT_EVERYAYAH_MANIFEST)
        assert len(ea) == 18528
        splits = validate_speaker_disjoint(tr, va, te)
        assert len(splits["train_speakers"]) >= 1
        assert len(splits["val_speakers"]) >= 1
        assert len(splits["test_speakers"]) >= 1

    def test_eval_benchmark_zero_oov(self) -> None:
        report = run_eval_benchmark()
        assert "taqlil_imalah_sample_50" in report
        assert "naql_sample_50" in report
        for name, info in report.items():
            if "oov_errors" in info:
                assert info["oov_errors"] == 0, f"OOV errors in slice {name}"


class TestFbankAndModel:
    def test_fbank_shape_and_numerical_sanity(self) -> None:
        cfg = FbankConfig()
        # 1.0 second 440 Hz sine wave at 16 kHz -> (16000 - 400) // 160 + 1 = 98 frames
        t = np.arange(16000, dtype=np.float32) / 16000.0
        wav = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        feats = extract_fbank(wav, cfg)
        assert feats.shape == (98, 80)
        assert feats.dtype == np.float32
        assert np.isfinite(feats).all()

    def test_model_causality_and_hafs_transfer(self) -> None:
        cfg = ModelConfig.from_preset("smoke")
        model = WarshCTCEncoder(cfg)
        model.eval()

        # Verify causality: perturbing the second half of audio must NOT alter early frames
        x1 = torch.randn(1, 80, 80)
        x2 = x1.clone()
        x2[:, 40:, :] += 5.0
        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)
        assert y1.shape[-1] == VOCAB_SIZE
        # Early subsampled frames (0..6) must be unaffected by frames >= 40
        assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-5)

        # Verify 45-class Hafs warm-start copies classes 0..44 cleanly
        hafs_sd = {
            "ctc_head.weight": torch.full((45, cfg.d_model), 0.123),
            "ctc_head.bias": torch.full((45,), -0.456),
        }
        loaded, partial = model.init_from_hafs_45_head(hafs_sd)
        assert partial == 2
        assert torch.allclose(model.ctc_head.weight[:45], hafs_sd["ctc_head.weight"])
        assert torch.allclose(model.ctc_head.bias[:45], hafs_sd["ctc_head.bias"])

    def test_lite_preset_param_count_in_tilawa_range(self) -> None:
        lite = WarshCTCEncoder(ModelConfig.from_preset("lite"))
        params_m = lite.num_parameters() / 1e6
        # ~20-35M matching Tilawa v6 Lite (~23.35M)
        assert 15.0 <= params_m <= 38.0


class TestEndToEndSmokeAndExport:
    def test_smoke_train_and_onnx_int8_parity(self, tmp_path: Path) -> None:
        metrics = run_local_smoke(out_dir=tmp_path / "run", steps=15, batch_size=8)
        assert metrics["loss_decreased"] is True
        assert (tmp_path / "run" / "ckpt.pt").exists()

        manifest = export_checkpoint_to_onnx(tmp_path / "run" / "ckpt.pt", tmp_path / "onnx")
        assert manifest["artifacts"]["fp32"]["bytes"] > 0
        assert manifest["artifacts"]["int8"]["bytes"] > 0
        assert manifest["artifacts"]["int8"]["bytes"] < manifest["artifacts"]["fp32"]["bytes"]
        assert manifest["parity"]["pt_vs_fp32_max_abs_diff"] < 1e-4
        assert manifest["parity"]["fp32_vs_int8_top1_agreement"] >= 0.85

    def test_modal_launcher_dry_run(self) -> None:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "modal" / "warsh_student_train.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(res.stdout)
        assert data["dry_run"] is True
        assert data["spec"]["stage"] == "mvp"
        assert "modal run modal/warsh_student_train.py" in data["launch_commands"]["mvp"]


class TestTilawaV6WarshTransfer:
    def test_v6_lite_param_count_matches_hafs_release(self) -> None:
        from tilawa_warsh.transfer import build_warsh_stream_model

        model = build_warsh_stream_model()
        params_m = model.param_count() / 1e6
        assert 23.0 <= params_m <= 23.8
        assert model.cfg.vocab_size == 48
        assert model.head_stream_phonemes.out_features == 48

    def test_hafs_v6_checkpoint_warm_start_if_present(self) -> None:
        from tilawa_warsh.transfer import DEFAULT_HAFS_CKPT, build_warsh_stream_model, init_warsh_from_hafs_v6

        if not DEFAULT_HAFS_CKPT.exists():
            pytest.skip("Tilawa v6 Hafs checkpoint not downloaded in this environment")
        model = build_warsh_stream_model()
        loaded, partial = init_warsh_from_hafs_v6(model, DEFAULT_HAFS_CKPT)
        assert loaded == 687
        assert partial == 2
        # Shared Hafs classes 0..44 must be copied; Warsh classes 45..47 stay independently initialized.
        assert model.head_stream_phonemes.weight.shape == (48, 320)

    def test_everyayah_leading_nul_mp3_header_is_accepted(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "download_warsh_audio", REPO_ROOT / "scripts" / "download_warsh_audio.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        payload = b"\x00" * 417 + b"\xff\xfb\x90\xc0" + b"\x00" * 200
        assert mod.looks_like_mp3(payload) is True
        assert mod.looks_like_mp3(b"<!DOCTYPE html>" + b"x" * 200) is False

    def test_reciter_specific_everyayah_numbering(self) -> None:
        from tilawa_warsh.audio_io import abdulbasit_file_ayah, clip_paths, clip_stem

        cache = Path("/tmp/warsh-cache")
        dosary = clip_paths(cache, "(Warsh) Ibrahim Al-Dosary", 1, 2, ayah_warsh=1)[1]
        basit = clip_paths(cache, "(Warsh) Abdul Basit", 1, 2, ayah_warsh=1)[1]
        assert dosary.name == "001002.wav"
        assert basit.name == "001001.wav"
        assert clip_stem("(Warsh) Abdul Basit", 2, 2, 1) == "002001"
        assert abdulbasit_file_ayah(26, 209) == 209
        assert abdulbasit_file_ayah(26, 210) is None
        assert abdulbasit_file_ayah(26, 211) == 212
        assert abdulbasit_file_ayah(26, 226) == 227
        assert abdulbasit_file_ayah(67, 8) == 8
        assert abdulbasit_file_ayah(67, 9) is None
        assert abdulbasit_file_ayah(67, 11) == 10
        assert abdulbasit_file_ayah(67, 31) == 30
