"""
checks/verify.py - evidence that the pipeline does what the brief asks (and counter-examples showing why
the less obvious design choices are needed). CPU only, ~1-2 minutes.

    python checks/verify.py | tee logs/verify.txt
"""
import math
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

import train as T  # noqa: E402

DATA = ROOT / "data" / "dataset"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)


def section(title):
    print(f"\n=== {title}", flush=True)


def is_mp4(path):
    with open(path, "rb") as f:
        return f.read(12)[4:8] == b"ftyp"


def main():
    torch.manual_seed(0)
    args = T.get_args([])
    train_df = pd.read_csv(DATA / "csvs" / "train.csv")
    train_audio = DATA / "audios" / "train"

    # ------------------------------------------------------------------------------------------------
    section("1. audio decoding (brief says mono 16 kHz wav; the files are not)")
    kinds, bad, dur_err = {}, [], []
    for split in ("train", "test"):
        for cid in pd.read_csv(DATA / "csvs" / f"{split}.csv")["filename"]:
            p = DATA / "audios" / split / f"{cid}.wav"
            w = T.load_audio(p)
            if is_mp4(p):
                kinds["mp4/aac"] = kinds.get("mp4/aac", 0) + 1
            else:
                with wave.open(str(p)) as wf:
                    key = f"riff {wf.getframerate()} Hz x{wf.getnchannels()}"
                    kinds[key] = kinds.get(key, 0) + 1
                    dur_err.append(abs(len(w) / T.SR - wf.getnframes() / wf.getframerate()))
            if w.ndim != 1 or w.dtype != np.float32 or not np.isfinite(w).all() or len(w) < T.SR:
                bad.append(cid)
    print("  formats found:", dict(sorted(kinds.items())))
    check("all 100 clips decode to finite float32 mono", not bad, f"bad={bad}")
    check("decoded 16 kHz length matches the RIFF header duration", max(dur_err) < 0.05,
          f"max |error| = {max(dur_err) * 1000:.1f} ms over {len(dur_err)} RIFF files")
    # independent reference for one 48 kHz stereo file: wave module + channel mean + scipy polyphase resampler
    for cid in train_df["filename"]:
        p = train_audio / f"{cid}.wav"
        if not is_mp4(p):
            with wave.open(str(p)) as wf:
                if wf.getnchannels() == 2 and wf.getframerate() == 48000:
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)
                    ref = resample_poly(raw.astype(np.float64).mean(1) / 32768.0, 1, 3)
                    ours = T.load_audio(p).astype(np.float64)
                    n = min(len(ref), len(ours))
                    r = np.corrcoef(ref[:n], ours[:n])[0, 1]
                    check("PyAV resample+downmix matches scipy reference (48 kHz stereo)", r > 0.99,
                          f"{cid}: correlation {r:.5f}")
                    break

    from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor
    fe = Wav2Vec2FeatureExtractor.from_pretrained(args.audio_model)
    x10 = T.load_audio(train_audio / f"{train_df.filename[0]}.wav", 10.0)
    hf = fe(x10, sampling_rate=T.SR, return_tensors="np").input_values[0]
    check("normalize_wav == Wav2Vec2FeatureExtractor(do_normalize=True)", np.allclose(T.normalize_wav(x10), hf, atol=1e-4),
          f"max |diff| {np.abs(T.normalize_wav(x10) - hf).max():.1e}")
    check("truncation keeps exactly max_audio_sec", len(x10) == 10 * T.SR, f"{len(x10)} samples")

    # ------------------------------------------------------------------------------------------------
    section("2. augmentation and worker RNG")
    g = 10 ** (4.0 / 20)
    resid = float(np.abs(T.normalize_wav(x10 * g) - T.normalize_wav(x10)).max())
    check("gain WITHOUT clipping is a no-op after per-utterance normalisation (why augment_wav clips)",
          resid < 1e-2, f"max |diff| {resid:.1e} on a unit-variance signal (only the 1e-7 epsilon differs)")
    y, gain_db, snr_db = T.augment_wav(x10, np.random.default_rng([1, 2, 3]))
    clipped = T.apply_gain(x10, gain_db).astype(np.float64)
    realised = 10 * np.log10(np.mean(clipped ** 2) / np.mean((y - clipped) ** 2))
    check("realised SNR equals the drawn SNR", abs(realised - snr_db) < 0.2,
          f"gain {gain_db:+.2f} dB, drawn SNR {snr_db:.2f} dB, measured {realised:.2f} dB")

    hot = T.load_audio(train_audio / "audio_80.wav", 30.0)  # AAC decode peaks at 1.068
    check("0 dB gain leaves a clip whose decoded peak exceeds 1.0 untouched (no train-only clipping)",
          float(np.abs(hot).max()) > 1.0 and np.array_equal(T.apply_gain(hot, 0.0), hot),
          f"peak {np.abs(hot).max():.3f}")

    tok = AutoTokenizer.from_pretrained(args.text_model)
    fake = {T.clip_key(train_audio, cid): {"text": "hello world", "words": []} for cid in train_df["filename"]}
    sub = train_df.iloc[:24]
    ds = T.GrammarDataset(sub, train_audio, fake, tok, max_audio_sec=2.0, train=True, seed=42)

    def draws(num_workers, epoch, seed=42):
        ds.seed = seed
        ds.set_epoch(epoch)
        out = []
        for b in T.make_loader(ds, 4, True, num_workers, seed, tok.pad_token_id):
            out += list(zip(b["idx"].tolist(), b["gain_db"].tolist(), b["snr_db"].tolist()))
        return out

    d_a, d_b, d_0, d_e2, d_s = draws(2, 1), draws(2, 1), draws(0, 1), draws(2, 2), draws(2, 1, seed=7)
    print("  first draws (idx, gain dB, SNR dB):", [(i, round(gd, 2), round(sd, 2)) for i, gd, sd in d_a[:4]])
    check("num_workers=2: all draws in an epoch are distinct (no worker repeats another)",
          len({(gd, sd) for _, gd, sd in d_a}) == len(d_a), f"{len(d_a)} samples")
    check("all gains in [-6, 6] dB and SNRs in [15, 30] dB",
          all(-6 <= gd <= 6 and 15 <= sd <= 30 for _, gd, sd in d_a))
    check("same seed, num_workers=2, run twice -> identical order and draws", d_a == d_b)
    check("num_workers=0 vs 2 -> identical order and draws", d_0 == d_a)
    check("next epoch -> fresh draws", not ({(gd, sd) for _, gd, sd in d_a} & {(gd, sd) for _, gd, sd in d_e2}))
    check("different seed -> different shuffle and draws", d_s != d_a)
    eval_ds = T.GrammarDataset(sub, train_audio, fake, tok, max_audio_sec=2.0, train=False)
    e1, e2 = eval_ds[3], eval_ds[3]
    ref = T.normalize_wav(T.load_audio(eval_ds.paths[3], 2.0))
    check("validation/test samples are un-augmented and bit-identical on repeat",
          torch.equal(e1["wav"], e2["wav"]) and np.array_equal(e1["wav"].numpy(), ref) and math.isnan(e1["gain_db"]))

    # ------------------------------------------------------------------------------------------------
    section("3. model: masking, packing, frozen encoders, fusion, output range")
    model = T.build_model(args, init_score=2.85).eval()
    coll = T.Collate(tok.pad_token_id)

    def item(i, sec, text):
        w = T.normalize_wav(T.load_audio(train_audio / f"{train_df.filename[i]}.wav", sec))
        return {"idx": i, "id": train_df.filename[i], "wav": torch.from_numpy(w),
                "input_ids": torch.tensor(tok(text)["input_ids"]), "label": 3.0, "gain_db": 0.0, "snr_db": 0.0}

    items = [item(0, 6.0, "i goes to the market yesterday"),
             item(1, 10.0, "people in the market are selling fish in the morning and a lot of meat " * 3)]
    run = lambda b: model(b["wav"], b["wav_lens"], b["input_ids"], b["attention_mask"])  # noqa: E731
    with torch.no_grad():
        batch = coll(items)
        out = run(batch)
        print(f"  batch: wav_lens={batch['wav_lens'].tolist()} token_lens={batch['attention_mask'].sum(1).tolist()}")
        for i in range(2):
            alone = run(coll([items[i]]))
            diffs = {k: float((alone[k][0] - out[k][i]).abs().max()) for k in ("a", "t", "c", "pred")}
            check(f"clip {i} alone == clip {i} inside a padded batch (a, t, c, pred)", max(diffs.values()) < 1e-4,
                  " ".join(f"{k}={v:.1e}" for k, v in diffs.items()))
        junk = {**batch, "wav": batch["wav"].clone()}
        junk["wav"][0, batch["wav_lens"][0]:] = 100 * torch.randn(int(batch["wav_lens"][1] - batch["wav_lens"][0]))
        check("garbage in padded audio samples does not change predictions", torch.allclose(run(junk)["pred"], out["pred"]))
        check("fusion gates sum to 1 over the 3 sources for every dimension",
              torch.allclose(out["gates"].sum(1), torch.ones_like(out["gates"][:, 0])), f"gates shape {tuple(out['gates'].shape)}")
        z = torch.tensor([-1e4, 0.0, 1e4])
        check("predictions bounded to [1, 5] by 1 + 4*sigmoid(z)",
              torch.equal(1 + 4 * torch.sigmoid(z), torch.tensor([1.0, 3.0, 5.0])) and bool(((out["pred"] >= 1) & (out["pred"] <= 5)).all()),
              f"preds {out['pred'].numpy().round(3)}")

        # Counter-example 1: wav2vec2-base's GroupNorm feature extractor makes zero padding leak into real frames
        enc, x = model.audio_encoder, items[0]["wav"][None]
        h_alone = enc(x).last_hidden_state
        h_pad = enc(torch.cat([x, torch.zeros(1, 4 * T.SR)], 1)).last_hidden_state[:, : h_alone.shape[1]]
        leak = float((h_alone - h_pad).abs().max())
        check("counter-example: zero-padding changes wav2vec2-base outputs (so we encode each clip alone)", leak > 1e-2,
              f"max |diff| on real frames = {leak:.3f}")

        # Counter-example 2: an unpacked BiGRU lets padding reach the backward direction
        gru, d = model.text_gru, model.d
        seq = torch.randn(1, 4, d)
        padded = torch.cat([seq, torch.zeros(1, 6, d)], 1)
        alone, _ = gru(seq)
        unpacked, _ = gru(padded)
        packed_out, _ = T.pad_packed_sequence(
            gru(T.pack_padded_sequence(padded, torch.tensor([4]), batch_first=True, enforce_sorted=False))[0],
            batch_first=True, total_length=10)
        check("packed BiGRU on padded input == BiGRU on the unpadded sequence",
              torch.allclose(packed_out[:, :4], alone, atol=1e-6) and bool((packed_out[:, 4:] == 0).all()))
        bwd_err = float((unpacked[:, :4, d // 2:] - alone[:, :, d // 2:]).abs().max())
        check("counter-example: WITHOUT packing the backward GRU direction sees the pads", bwd_err > 1e-3,
              f"max |diff| backward half = {bwd_err:.3f}")

        # Frozen encoders must stay deterministic in model.train()
        model.train()
        check("model.train() keeps both frozen encoders in eval mode",
              not model.audio_encoder.training and not model.text_encoder.training)
        r1, r2 = enc(x).last_hidden_state, enc(x).last_hidden_state
        check("frozen audio features identical across calls while the model is training", torch.equal(r1, r2))
        enc.train()  # counter-example: what plain .train() would do to the "frozen" encoder
        torch.manual_seed(1)
        s1 = enc(x).last_hidden_state
        s2 = enc(x).last_hidden_state
        check("counter-example: wav2vec2 in train mode is stochastic (dropout/LayerDrop/time masking)",
              not torch.equal(s1, s2), f"max |diff| {float((s1 - s2).abs().max()):.3f}")
        model.eval()

    # one optimisation step: gradients reach every trainable tensor, encoders untouched
    model.train()
    groups = T.build_param_groups(model, 1e-4, 1e-3, 0.01)
    opt = torch.optim.AdamW([{k: g[k] for k in ("params", "lr", "weight_decay")} for g in groups])
    enc_before = [p.detach().clone() for p in model.audio_encoder.parameters()][:5]
    txt_before = [p.detach().clone() for p in model.text_encoder.parameters()][:5]
    batch = coll(items)
    pred = run(batch)["pred"]
    loss = torch.nn.functional.l1_loss(pred, batch["labels"]) + torch.nn.functional.mse_loss(pred, batch["labels"])
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.abs().sum())]
    check("every trainable tensor receives a gradient", not no_grad, f"tensors without grad: {no_grad}")
    check("frozen encoders receive no gradient",
          all(p.grad is None for n, p in model.named_parameters() if n.startswith(T.ENCODER_PREFIXES)))
    opt.step()
    check("frozen encoder weights unchanged after an optimiser step",
          all(torch.equal(a, b) for a, b in zip(enc_before, list(model.audio_encoder.parameters())[:5]))
          and all(torch.equal(a, b) for a, b in zip(txt_before, list(model.text_encoder.parameters())[:5])))
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  frozen={n_frozen:,} trainable={n_train:,}")

    # ------------------------------------------------------------------------------------------------
    section("4. optimiser groups and LR schedule")
    for g in groups:
        print(f"  {g['name']:<13} lr={g['lr']:.0e} wd={g['weight_decay']:.2f} tensors={len(g['params']):>2} "
              f"e.g. {g['param_names'][:3]}")
    by_name = {n: g["name"] for g in groups for n in g["param_names"]}
    check("exactly 4 groups, every trainable tensor in exactly one",
          len(groups) == 4 and len(by_name) == sum(len(g["params"]) for g in groups)
          == len([p for p in model.parameters() if p.requires_grad]))
    shapes = dict(model.named_parameters())
    check("no-decay groups = all biases, LayerNorm params and layer-weight scalars (and nothing else)",
          all((shapes[n].ndim <= 1) == g.endswith("no_decay") for n, g in by_name.items())
          and by_name["audio_mix.layer_logits"] == "head/no_decay" and by_name["cross_norm.weight"] == "seq/no_decay")
    check("sequence layers on lr_seq; scalars, gate and MLP head on lr_head",
          all(by_name[n].startswith("seq") for n in by_name if n.split(".")[0] in
              ("audio_proj", "audio_tf", "audio_pool", "text_proj", "text_gru", "text_pool_proj", "cross_attn", "cross_norm"))
          and all(by_name[n].startswith("head") for n in by_name if n.split(".")[0] in T.HEAD_GROUP_MODULES))
    dummy = torch.nn.Parameter(torch.zeros(1))
    o = torch.optim.AdamW([{"params": [dummy], "lr": 1e-3}])
    s = torch.optim.lr_scheduler.LambdaLR(o, T.warmup_cosine(70, 7))
    lrs = []
    for _ in range(70):
        lrs.append(o.param_groups[0]["lr"])
        o.step()
        s.step()
    print("  lr at steps 0,3,6,7,38,69:", [f"{lrs[i]:.2e}" for i in (0, 3, 6, 7, 38, 69)])
    check("linear warmup to the peak, then cosine decay towards 0",
          all(a < b for a, b in zip(lrs[:7], lrs[1:7])) and abs(lrs[6] - 1e-3) < 1e-12
          and all(a >= b for a, b in zip(lrs[6:], lrs[7:])) and lrs[-1] < 1e-5 and abs(lrs[38] - 5e-4) < 3e-5)

    # ------------------------------------------------------------------------------------------------
    section("5. metrics")
    rng = np.random.default_rng(0)
    yt = rng.uniform(1, 5, 52)
    yp = yt + rng.normal(0, 0.6, 52)
    m = T.regression_metrics(yt, yp)
    check("Pearson matches scipy.stats.pearsonr, RMSE matches a direct computation",
          abs(m["pearson"] - pearsonr(yt, yp)[0]) < 1e-12 and abs(m["rmse"] - math.sqrt(np.mean((yt - yp) ** 2))) < 1e-12,
          f"r={m['pearson']:.4f} rmse={m['rmse']:.4f}")
    per_batch = np.mean([T.regression_metrics(yt[i:i + 4], yp[i:i + 4])["pearson"] for i in range(0, 52, 4)])
    print(f"  (averaging per-batch Pearson would give {per_batch:.4f} instead of {m['pearson']:.4f})")
    check("constant predictions give NaN Pearson instead of a crash", math.isnan(T.regression_metrics(yt, np.full(52, 3.0))["pearson"]))

    # ------------------------------------------------------------------------------------------------
    section("6. transcripts aligned to the audio window")
    entry = {"text": "a b c d", "words": [["a", 0.0, 1.0], ["b", 1.0, 2.0], ["c", 29.5, 30.4], ["d", 30.2, 31.0]]}
    check("only words starting before max_audio_sec are kept", T.transcript_for_window(entry, 30.0) == "a b c")
    loop = "so I I I went to the market . " + "Thank you very much. " * 6 + "bye"
    toks = loop.split()
    check("Whisper loops collapse to one copy; single-word disfluency kept",
          " ".join(toks[j] for j in T.collapse_repeats(toks)) == "so I I I went to the market . Thank you very much. bye")
    stutter = "I prepared food for my for my for my brother".split()
    check("short genuine repetition (3 copies) is not removed", len(T.collapse_repeats(stutter)) == len(stutter))
    toks = "Bye. Bye. Bye. Bye. Bye. Bye. Bye. so I I I".split()
    check("single-word loops (>= 6 copies) collapse; 'I I I' is kept",
          " ".join(toks[j] for j in T.collapse_repeats(toks)) == "Bye. so I I I")
    seam = [["a", 40.0, 0], ["b", 41.0, 0], ["and", 49.04, 0], ["a", 40.0, 0], ["b", 41.0, 0], ["and", 49.06, 0],
            ["next", 51.2, 0]]
    check("chunk-seam re-emission is dropped, including the doubled seam word",
          [w[0] for w in T.drop_chunk_overlaps(seam)] == ["a", "b", "and", "next"])
    frozen = [[f"w{i}", 10.0 + i * 0.3, 0] for i in range(5)] + [["x", 29.98, 0]] * 12 + [["ok", 32.0, 0]]
    check("zero-duration runs of >= 10 words are dropped; shorter misaligned runs are kept",
          len(T.drop_frozen_runs(frozen)) == 6 and len(T.drop_frozen_runs([["my", 23.22, 0]] * 8)) == 8)
    tpath = ROOT / "transcripts.json"
    if tpath.exists():
        import json
        tr = json.loads(tpath.read_text(encoding="utf-8"))
        kept = [len(T.transcript_for_window(e, 30.0).split()) / max(1, len(e["text"].split())) for e in tr.values()]
        print(f"  {len(tr)} transcripts; at 30 s the model sees {np.mean(kept):.0%} of each transcript's words on average")
        raw_rate = {k: len(e["words"]) / e["duration_s"] for k, e in tr.items()}
        clean_rate = {k: len(T.transcript_for_window(e, None).split()) / e["duration_s"] for k, e in tr.items()}
        loops = sorted(k for k in tr if raw_rate[k] - clean_rate[k] > 0.2)
        print(f"  de-looped clips: {loops}; max words/s raw {max(raw_rate.values()):.2f} -> cleaned {max(clean_rate.values()):.2f}")
        check("after cleaning no transcript exceeds a plausible 3.5 words/s", max(clean_rate.values()) < 3.5)

        def nonmonotonic(ws):
            front = -1e9
            for w in ws:
                if w[1] is not None:
                    if w[1] < front - 0.5:
                        return True
                    front = max(front, w[1])
            return False

        raw_bad = [k for k, e in tr.items() if nonmonotonic(e["words"])]
        clean_bad = [k for k, e in tr.items() if nonmonotonic(T.drop_frozen_runs(T.drop_chunk_overlaps(e["words"])))]
        check("chunk seams: timestamps run backwards in the raw ASR output, never after cleaning",
              raw_bad and not clean_bad, f"raw: {len(raw_bad)} clips {raw_bad[:4]}..., cleaned: {len(clean_bad)}")

        def longest_frozen(ws):
            best = run = 1
            for a, b in zip(ws, ws[1:]):
                run = run + 1 if None not in (a[1], b[1]) and abs(a[1] - b[1]) < 0.01 else 1
                best = max(best, run)
            return best

        worst_raw = max(longest_frozen(e["words"]) for e in tr.values())
        worst_clean = max(longest_frozen(T.drop_frozen_runs(T.drop_chunk_overlaps(e["words"]))) for e in tr.values())
        check("no zero-duration run of >= 10 words survives cleaning", worst_clean < 10,
              f"longest raw run {worst_raw} words, cleaned {worst_clean}")
        paths = T.clip_paths(DATA / "csvs" / "train.csv", train_audio)
        paths.update(T.clip_paths(DATA / "csvs" / "test.csv", DATA / "audios" / "test"))
        check("every cached transcript's sha1 matches its audio file", not T.transcripts_to_update(paths, tr)[0])
        swapped = {"test/audio_99": DATA / "audios" / "test" / "audio_45.wav"}
        check("same split/id but different audio -> re-transcribed, not served from the cache",
              T.transcripts_to_update(swapped, tr)[0] == ["test/audio_99"])
        n_clips = sum(len(pd.read_csv(DATA / "csvs" / f"{s}.csv")) for s in ("train", "test"))
        check("every train/test clip has its own non-empty transcript (keys are split/id)",
              len(tr) == n_clips and all(tr.get(f"{s}/{c}", {}).get("text") for s in ("train", "test")
                                         for c in pd.read_csv(DATA / "csvs" / f"{s}.csv")["filename"]), f"{len(tr)} entries")
        check("audio_160 (in both splits, different recordings) gets two different transcripts",
              tr["train/audio_160"]["text"] != tr["test/audio_160"]["text"]
              and tr["train/audio_160"]["duration_s"] != tr["test/audio_160"]["duration_s"])

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
