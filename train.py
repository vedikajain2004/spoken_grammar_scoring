"""
train.py - spoken grammar scoring (1-5) from an audio clip and its transcript.

Everything needed for training lives in this file: audio decoding, ASR transcripts (cached),
dataset/augmentation, the model, the optimiser/schedule and the training loop.

    python train.py                      # train with defaults (device auto: cuda if present, else cpu)
    python train.py --device cpu         # CPU run (mandatory compatibility)
    python train.py --transcribe_only    # just build transcripts.json for train + test clips

Data facts this code is written against (checked, not taken from the brief):
  * The ".wav" files are a mix of RIFF PCM at 8 / 16 / 22.05 / 44.1 / 48 kHz (9 stereo) and
    MP4/AAC files renamed to .wav  -> decode everything with PyAV, resample to 16 kHz mono.
  * Labels are half-point scores 1.0 ... 5.0 (not integers). No transcripts are provided -> Whisper.
"""
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

SR = 16000
ROOT = Path(__file__).resolve().parent
ENCODER_PREFIXES = ("audio_encoder.", "text_encoder.")


# =========================================================================================
# Audio I/O
# =========================================================================================
def load_audio(path, max_sec=None):
    """Decode any file PyAV/FFmpeg understands to float32 mono 16 kHz, keeping at most max_sec."""
    limit = None if max_sec is None else int(round(max_sec * SR))
    chunks, n = [], 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)

        def take(frames):
            nonlocal n
            for fr in frames:
                a = fr.to_ndarray().reshape(-1)  # packed float, 1 channel -> (1, samples)
                chunks.append(a)
                n += a.shape[0]

        for frame in container.decode(stream):
            take(resampler.resample(frame))
            if limit is not None and n >= limit:
                break
        else:
            take(resampler.resample(None))  # flush samples still buffered in the resampler
    wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    return wav[:limit] if limit is not None else wav


def normalize_wav(wav):
    """wav2vec2 pre-processing: per-utterance zero mean / unit variance (Wav2Vec2FeatureExtractor)."""
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)).astype(np.float32)


def apply_gain(wav, gain_db):
    """Gain with clipping at the recording's ceiling: max(1.0, original peak). A few AAC clips decode with
    peaks slightly above 1.0 (up to 1.068); clipping those at 1.0 would distort them even at 0 dB, which
    validation/test audio never sees."""
    ceiling = max(1.0, float(np.abs(wav).max())) if wav.size else 1.0
    return np.clip(wav * (10.0 ** (gain_db / 20.0)), -ceiling, ceiling)


def augment_wav(wav, rng):
    """Train-only: random gain in [-6, +6] dB, then Gaussian noise at a random SNR in [15, 30] dB.

    The gain is followed by clipping to the [-1, 1] range of the recording. Without that clip the
    gain would be a mathematical no-op, because normalize_wav() divides the scale back out."""
    gain_db = float(rng.uniform(-6.0, 6.0))
    wav = apply_gain(wav, gain_db)
    snr_db = float(rng.uniform(15.0, 30.0))
    p_signal = float(np.mean(wav.astype(np.float64) ** 2))
    noise_std = math.sqrt(p_signal / (10.0 ** (snr_db / 10.0)))
    wav = wav + rng.standard_normal(wav.shape[0]).astype(np.float32) * noise_std
    return wav.astype(np.float32), gain_db, snr_db


# =========================================================================================
# Transcripts (Whisper ASR, cached in transcripts.json with word timestamps)
# =========================================================================================
def ensure_transcripts(paths_by_id, cache_path, asr_model="openai/whisper-small", device="auto"):
    """Return {"<split>/<clip_id>": {"text", "words": [[word, start_s, end_s], ...]}}, transcribing missing clips.

    Keys include the split because ids are not unique across splits: audio_160 is in both train.csv and
    test.csv, and the two files are different recordings (45 s RIFF vs 60 s AAC)."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo, sigs = transcripts_to_update(paths_by_id, cache)
    stale = [k for k in todo if k in cache]
    if stale:
        print(f"[asr] {len(stale)} cached transcripts were made from different audio (same split/id, other "
              f"content) -> re-transcribing: {stale[:5]}", flush=True)
    if not todo:
        return cache
    from transformers import pipeline

    dev = resolve_device(device)
    print(f"[asr] transcribing {len(todo)} clips with {asr_model} on {dev} ...", flush=True)
    # fp16 + batched 30 s chunks on GPU: ~6 s per 60 s clip vs ~22 s in fp32 unbatched (measured)
    asr = pipeline("automatic-speech-recognition", model=asr_model, device=dev, chunk_length_s=30,
                   dtype=torch.float16 if dev == "cuda" else torch.float32)
    t0 = time.time()
    for i, cid in enumerate(todo, 1):
        wav = load_audio(paths_by_id[cid])  # full clip; the dataset cuts words to the audio window
        out = asr({"raw": wav, "sampling_rate": SR}, return_timestamps="word", batch_size=4,
                  generate_kwargs={"language": "en", "task": "transcribe"})
        words = [[c["text"].strip(), c["timestamp"][0], c["timestamp"][1]] for c in out.get("chunks", [])]
        cache[cid] = {"text": out["text"].strip(), "words": words, "duration_s": round(len(wav) / SR, 2),
                      "sha1": sigs[cid]}
        tmp = cache_path.with_suffix(".tmp")  # atomic replace: readers never see a half-written file
        tmp.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_path)
        print(f"[asr] {i}/{len(todo)} {cid} ({len(wav) / SR:.1f}s, {len(words)} words, "
              f"{time.time() - t0:.0f}s elapsed): {out['text'][:80].strip()}", flush=True)
    return cache


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def transcripts_to_update(paths_by_id, cache):
    """Keys with no cached transcript, or whose cached transcript was made from a different file. The cache
    key is "<split>/<id>", so a new data set reusing those names must not silently get our old transcripts."""
    sigs = {k: file_sha1(p) for k, p in paths_by_id.items()}
    return [k for k in paths_by_id if cache.get(k, {}).get("sha1") != sigs[k]], sigs


def drop_chunk_overlaps(words, tol=0.5, tail=0.25):
    """Remove spans that chunked Whisper emitted twice.

    The ASR pipeline decodes overlapping 30 s windows and stitches them. On 10 of the 100 clips the stitch
    failed: word start times jump back to a window start (e.g. 49.0 s -> 40.0 s) and ~10 s of speech is
    repeated, which a grammar model would read as the speaker repeating themselves. Keep only words that
    move forward in time; while skipping a re-emitted span, also drop the copy of the last kept word
    (start within `tail` s of it), which otherwise shows up as a fake "and and" at the seam."""
    out, frontier, skipping = [], float("-inf"), False
    for w in words:
        start = w[1]
        if start is None:
            if not skipping:
                out.append(w)
            continue
        if start < frontier - tol or (skipping and start <= frontier + tail):
            skipping = True
            continue
        skipping = False
        out.append(w)
        frontier = max(frontier, start)
    return out


def drop_frozen_runs(words, min_run=10, eps=0.01):
    """Drop runs of >= min_run consecutive words that all share one start time.

    Ten words cannot be spoken in zero seconds. Every such run in the data is a Whisper hallucination: loops
    longer than collapse_repeats' 15-word window (audio_274: 369 words all at 29.98 s, inside the 30 s
    training window) and invented sign-offs ("Thank you for watching. I'll see you in the next video.").
    Genuine words whose timestamps Whisper failed to align come in runs of at most 8 and are kept."""
    out, i = [], 0
    while i < len(words):
        j = i
        while (j + 1 < len(words) and words[i][1] is not None and words[j + 1][1] is not None
               and abs(words[j + 1][1] - words[i][1]) < eps):
            j += 1
        if j - i + 1 < min_run:
            out.extend(words[i: j + 1])
        i = j + 1
    return out


def collapse_repeats(tokens, min_n=1, max_n=15, min_repeats=4, min_repeats_single=6):
    """Indices of tokens to keep after removing Whisper hallucination loops.

    Whisper sometimes loops ("Thank you very much. Thank you very much. ..." x30) on silence or noise at
    the end of a clip (found on audio_6, audio_85, audio_89, audio_274, audio_275: up to 28 copies). A phrase of
    2-15 words repeated >= 4 times back to back, or a single word repeated >= 6 times ("Bye. Bye. Bye. ..."
    on audio_89), is kept once. Real disfluencies are kept: "I I I" (3 copies) and short runs such as
    "for my for my for my brother" (audio_104, 3 copies)."""
    norm = [re.sub(r"[^\w']", "", t.lower()) for t in tokens]  # compare ignoring case and punctuation
    keep, i = [], 0
    while i < len(tokens):
        for n in range(min_n, max_n + 1):  # shortest period first: a 12-word block is also "3x a 4-word phrase"
            reps = 1
            while i + (reps + 1) * n <= len(tokens) and norm[i + reps * n: i + (reps + 1) * n] == norm[i: i + n]:
                reps += 1
            if reps >= (min_repeats_single if n == 1 else min_repeats):
                keep.extend(range(i, i + n))
                i += reps * n
                break
        else:
            keep.append(i)
            i += 1
    return keep


def transcript_for_window(entry, max_sec):
    """Cleaned transcript (chunk-seam duplicates, zero-duration hallucinations and loops removed), keeping only the words that
    start inside the first max_sec seconds so the text matches the truncated audio."""
    words = entry.get("words") or []
    if not words:
        toks = entry["text"].split()
        return " ".join(toks[j] for j in collapse_repeats(toks))
    words = drop_frozen_runs(drop_chunk_overlaps(words))
    words = [words[j] for j in collapse_repeats([w for w, _, _ in words])]
    return " ".join(w for w, start, _ in words if max_sec is None or start is None or start < max_sec)


# =========================================================================================
# Data
# =========================================================================================
def stratified_split(df, val_frac, seed):
    """Seeded stratified hold-out on coarse score bins (labels are skewed towards 2-3)."""
    rng = np.random.default_rng(seed)
    bins = np.clip(np.floor(df["label"].to_numpy(dtype=float)), 2, 4)
    is_val = np.zeros(len(df), dtype=bool)
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        rng.shuffle(idx)
        is_val[idx[: max(1, int(round(len(idx) * val_frac)))]] = True
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


class GrammarDataset(Dataset):
    """Reads each clip from disk when requested: decode -> truncate -> (train) augment -> normalise."""

    def __init__(self, df, audio_dir, transcripts, tokenizer, max_audio_sec, train, seed=0, max_tokens=512):
        self.ids = df["filename"].astype(str).tolist()
        self.labels = (df["label"].astype(float).tolist() if "label" in df.columns
                       else [float("nan")] * len(df))
        self.paths = [Path(audio_dir) / f"{cid}.wav" for cid in self.ids]
        self.max_audio_sec, self.train, self.seed, self.epoch = max_audio_sec, train, seed, 0
        self.texts = [transcript_for_window(transcripts[clip_key(audio_dir, cid)], max_audio_sec) for cid in self.ids]
        # Transcripts are fixed, so tokenise once here (also keeps the tokenizer out of the workers).
        self.token_ids = [tokenizer(t, truncation=True, max_length=max_tokens)["input_ids"] for t in self.texts]

    def set_epoch(self, epoch):
        self.epoch = epoch  # workers are re-created every epoch (persistent_workers=False), so this propagates

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        wav = load_audio(self.paths[idx], self.max_audio_sec)  # 1) read from disk + truncate
        if wav.shape[0] < SR // 10:  # guard: wav2vec2's CNN needs a minimum length
            wav = np.pad(wav, (0, SR // 10 - wav.shape[0]))
        gain_db = snr_db = float("nan")
        if self.train:  # 2) train-only augmentation
            # The RNG depends only on (seed, epoch, sample index): no two workers can share a stream,
            # and the draws are identical for any num_workers / worker assignment -> reproducible.
            rng = np.random.default_rng([self.seed, self.epoch, idx])
            wav, gain_db, snr_db = augment_wav(wav, rng)
        wav = normalize_wav(wav)  # 3) pre-processing
        return {"idx": idx, "id": self.ids[idx], "wav": torch.from_numpy(wav),
                "input_ids": torch.tensor(self.token_ids[idx], dtype=torch.long),
                "label": self.labels[idx], "gain_db": gain_db, "snr_db": snr_db}


class Collate:
    """Pads variable-length clips and token sequences; keeps true lengths for the masks."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        bsz = len(batch)
        wav_lens = torch.tensor([b["wav"].shape[0] for b in batch], dtype=torch.long)
        wav = torch.zeros(bsz, int(wav_lens.max()))
        tok_lens = torch.tensor([b["input_ids"].shape[0] for b in batch], dtype=torch.long)
        input_ids = torch.full((bsz, int(tok_lens.max())), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, b in enumerate(batch):
            wav[i, : wav_lens[i]] = b["wav"]
            input_ids[i, : tok_lens[i]] = b["input_ids"]
            attention_mask[i, : tok_lens[i]] = 1
        return {"wav": wav, "wav_lens": wav_lens, "input_ids": input_ids, "attention_mask": attention_mask,
                "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
                "ids": [b["id"] for b in batch], "idx": torch.tensor([b["idx"] for b in batch]),
                "gain_db": torch.tensor([b["gain_db"] for b in batch], dtype=torch.float64),
                "snr_db": torch.tensor([b["snr_db"] for b in batch], dtype=torch.float64)}


def seed_worker(worker_id):
    """Belt and braces: give each worker distinct, reproducible global RNGs (torch seeds base+worker_id)."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, batch_size, shuffle, num_workers, seed, pad_id):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=Collate(pad_id), worker_init_fn=seed_worker, generator=g,
                      persistent_workers=False)


# =========================================================================================
# Model
# =========================================================================================
class LayerMix(nn.Module):
    """Learnable softmax-weighted sum over an encoder's hidden layers (one scalar per layer)."""

    def __init__(self, n_layers):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))  # zeros -> uniform average at init

    def forward(self, stacked):  # (L, B, T, H)
        w = torch.softmax(self.layer_logits, dim=0)
        return torch.einsum("l,lbth->bth", w, stacked)


class MaskedAttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, pad_mask):  # x (B,T,d), pad_mask (B,T) True = padding
        s = self.score(x).squeeze(-1).masked_fill(pad_mask, float("-inf"))
        w = torch.softmax(s, dim=-1)
        return torch.einsum("bt,btd->bd", w, x)


def masked_mean(x, pad_mask):
    keep = (~pad_mask).unsqueeze(-1).to(x.dtype)
    return (x * keep).sum(1) / keep.sum(1).clamp_min(1.0)


class GrammarScorer(nn.Module):
    def __init__(self, audio_encoder, text_encoder, d=256, dropout=0.1, init_score=3.0):
        super().__init__()
        self.audio_encoder, self.text_encoder = audio_encoder, text_encoder
        for p in list(audio_encoder.parameters()) + list(text_encoder.parameters()):
            p.requires_grad_(False)
        a_hidden, t_hidden = audio_encoder.config.hidden_size, text_encoder.config.hidden_size
        # 1) audio stream
        self.audio_mix = LayerMix(audio_encoder.config.num_hidden_layers + 1)
        self.audio_proj = nn.Linear(a_hidden, d)
        self.audio_tf = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=4 * d, dropout=dropout,
                                                   batch_first=True)
        self.audio_pool = MaskedAttentionPool(d)
        # 2) text stream
        self.text_mix = LayerMix(text_encoder.config.num_hidden_layers + 1)
        self.text_proj = nn.Linear(t_hidden, d)
        self.text_gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.text_pool_proj = nn.Linear(2 * d, d)
        # 3) cross-modal attention
        self.cross_attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.cross_drop = nn.Dropout(dropout)
        self.cross_norm = nn.LayerNorm(d)
        # 4) three-way gated fusion
        self.gate = nn.Linear(3 * d, 3 * d)
        # 5) head; output = 1 + 4 * sigmoid(z) keeps every prediction inside [1, 5]
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1))
        p0 = min(max((init_score - 1.0) / 4.0, 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head[-1].bias, math.log(p0 / (1 - p0)))  # start at the train mean
        self.d = d

    def train(self, mode=True):
        super().train(mode)
        # Frozen encoders always stay in eval mode: otherwise BERT dropout, wav2vec2 LayerDrop and
        # wav2vec2's SpecAugment-style time masking would randomly change the "frozen" features.
        self.audio_encoder.eval()
        self.text_encoder.eval()
        return self

    def encode_audio(self, wav, wav_lens):
        # wav2vec2-base normalises its first conv layer with GroupNorm over *time*, so zero padding in a
        # batch changes the features of the real frames. Run each clip at its true length instead.
        feats = []
        with torch.no_grad():
            for i in range(wav.shape[0]):
                hs = self.audio_encoder(wav[i: i + 1, : int(wav_lens[i])], output_hidden_states=True).hidden_states
                feats.append(torch.stack(hs, dim=0)[:, 0])  # (L, T_i, H)
        n_layers, hidden = feats[0].shape[0], feats[0].shape[-1]
        t_max = max(f.shape[1] for f in feats)
        stacked = wav.new_zeros(n_layers, len(feats), t_max, hidden)
        pad = torch.ones(len(feats), t_max, dtype=torch.bool, device=wav.device)
        for i, f in enumerate(feats):
            stacked[:, i, : f.shape[1]] = f
            pad[i, : f.shape[1]] = False
        return stacked, pad

    def forward(self, wav, wav_lens, input_ids, attention_mask):
        # ---- 1) audio stream -> a, frame sequence a_seq
        stacked, a_pad = self.encode_audio(wav, wav_lens)
        a_seq = self.audio_proj(self.audio_mix(stacked))
        a_seq = self.audio_tf(a_seq, src_key_padding_mask=a_pad)
        a_seq = a_seq.masked_fill(a_pad.unsqueeze(-1), 0.0)  # padded rows are undefined; zero them
        a = self.audio_pool(a_seq, a_pad)
        # ---- 2) text stream -> t, token sequence t_seq
        with torch.no_grad():
            hs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask,
                                   output_hidden_states=True).hidden_states
        x = self.text_proj(self.text_mix(torch.stack(hs, dim=0)))
        t_pad = attention_mask == 0
        lens = attention_mask.sum(1).cpu()
        packed = pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
        t_seq, _ = pad_packed_sequence(self.text_gru(packed)[0], batch_first=True, total_length=x.shape[1])
        t_max = t_seq.masked_fill(t_pad.unsqueeze(-1), float("-inf")).max(dim=1).values
        t = self.text_pool_proj(torch.cat([masked_mean(t_seq, t_pad), t_max], dim=-1))
        # ---- 3) cross-modal attention: text tokens (queries) attend to audio frames (keys/values)
        attn, _ = self.cross_attn(t_seq, a_seq, a_seq, key_padding_mask=a_pad, need_weights=False)
        c = masked_mean(self.cross_norm(t_seq + self.cross_drop(attn)), t_pad)
        # ---- 4) gated fusion: softmax over the 3 sources, separately for every dimension
        sources = torch.stack([a, t, c], dim=1)  # (B, 3, d)
        gates = torch.softmax(self.gate(torch.cat([a, t, c], dim=-1)).view(-1, 3, self.d), dim=1)
        fused = (gates * sources).sum(dim=1)
        # ---- 5) head
        pred = 1.0 + 4.0 * torch.sigmoid(self.head(fused).squeeze(-1))
        return {"pred": pred, "a": a, "t": t, "c": c, "gates": gates}


def build_model(args, init_score=3.0):
    from transformers import AutoModel, Wav2Vec2Model

    audio_encoder = Wav2Vec2Model.from_pretrained(args.audio_model).float()
    text_encoder = AutoModel.from_pretrained(args.text_model).float()
    return GrammarScorer(audio_encoder, text_encoder, d=args.d, dropout=args.dropout, init_score=init_score)


def trainable_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith(ENCODER_PREFIXES)}


# =========================================================================================
# Optimiser, schedule, metrics
# =========================================================================================
HEAD_GROUP_MODULES = ("audio_mix", "text_mix", "gate", "head")  # layer-weight scalars, gate, MLP head


def build_param_groups(model, lr_seq, lr_head, weight_decay):
    """4 AdamW groups: {sequence layers, scalars/gate/head} x {decay, no decay}.
    No decay for biases, LayerNorm parameters and the layer-weight scalars (all the 1-D tensors)."""
    spec = {"seq/decay": (lr_seq, weight_decay), "seq/no_decay": (lr_seq, 0.0),
            "head/decay": (lr_head, weight_decay), "head/no_decay": (lr_head, 0.0)}
    members = {k: [] for k in spec}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "head" if name.split(".")[0] in HEAD_GROUP_MODULES else "seq"
        no_decay = p.ndim <= 1 or "layer_logits" in name
        members[f"{part}/{'no_decay' if no_decay else 'decay'}"].append((name, p))
    n_assigned = sum(len(v) for v in members.values())
    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_assigned == n_trainable, "every trainable tensor must be in exactly one group"
    assert all(members.values()), "no parameter group may be empty"
    return [{"name": k, "params": [p for _, p in members[k]], "param_names": [n for n, _ in members[k]],
             "lr": spec[k][0], "weight_decay": spec[k][1]} for k in spec]


def warmup_cosine(total_steps, warmup_steps):
    """LR multiplier: linear warmup to 1, then cosine decay to 0. Stepped once per optimiser step."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return f


def regression_metrics(y_true, y_pred):
    """Pearson r and RMSE over the whole set (all predictions together, not per batch)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    if len(y_true) < 2 or y_true.std() < 1e-12 or y_pred.std() < 1e-12:
        pearson = float("nan")  # undefined for constant inputs
    else:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {"pearson": pearson, "rmse": rmse}


def to_device(batch, device):
    keys = ("wav", "wav_lens", "input_ids", "attention_mask", "labels")
    return {k: (batch[k].to(device) if k in keys else batch[k]) for k in batch}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, preds, labels = [], [], []
    for batch in loader:
        b = to_device(batch, device)
        out = model(b["wav"], b["wav_lens"], b["input_ids"], b["attention_mask"])
        ids += batch["ids"]
        preds.append(out["pred"].float().cpu())
        labels.append(batch["labels"])
    return ids, torch.cat(preds).numpy(), torch.cat(labels).numpy()


# =========================================================================================
# Misc
# =========================================================================================
def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clip_key(audio_dir, cid):
    """Transcript cache key "<split>/<id>" (ids repeat across splits, see ensure_transcripts)."""
    return f"{Path(audio_dir).name}/{cid}"


def clip_paths(csv_path, audio_dir):
    df = pd.read_csv(csv_path)
    return {clip_key(audio_dir, cid): Path(audio_dir) / f"{cid}.wav" for cid in df["filename"].astype(str)}


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=str(ROOT / "data" / "dataset"))
    p.add_argument("--transcripts", default=str(ROOT / "transcripts.json"))
    p.add_argument("--asr_model", default="openai/whisper-small")
    p.add_argument("--transcribe_only", action="store_true", help="build transcripts for train+test and exit")
    p.add_argument("--audio_model", default="facebook/wav2vec2-base")
    p.add_argument("--text_model", default="google-bert/bert-base-uncased")
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_audio_sec", type=float, default=30.0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr_seq", type=float, default=1e-4, help="projections, Transformer layer, GRU, cross-attention")
    p.add_argument("--lr_head", type=float, default=1e-3, help="layer-weight scalars, gate, MLP head")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--w_l1", type=float, default=1.0, help="weight of the L1 loss term")
    p.add_argument("--w_mse", type=float, default=1.0, help="weight of the MSE loss term")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--out_dir", default=str(ROOT / "runs" / "default"))
    p.add_argument("--log_every", type=int, default=2, help="print a progress line every N optimiser steps")
    return p.parse_args(argv)


# =========================================================================================
# Training
# =========================================================================================
def main(args):
    set_seed(args.seed)
    device = resolve_device(args.device)
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_audio = data_dir / "audios" / "train"

    if args.transcribe_only:
        paths = clip_paths(data_dir / "csvs" / "train.csv", train_audio)
        paths.update(clip_paths(data_dir / "csvs" / "test.csv", data_dir / "audios" / "test"))
        ensure_transcripts(paths, args.transcripts, args.asr_model)
        return
    transcripts = ensure_transcripts(clip_paths(data_dir / "csvs" / "train.csv", train_audio),
                                     args.transcripts, args.asr_model)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)

    df = pd.read_csv(data_dir / "csvs" / "train.csv")
    train_df, val_df = stratified_split(df, args.val_frac, args.seed)
    train_df.to_csv(out_dir / "train_split.csv", index=False)
    val_df.to_csv(out_dir / "val_split.csv", index=False)
    train_mean = float(train_df["label"].mean())
    print(f"device={device} | train={len(train_df)} val={len(val_df)} | train label mean={train_mean:.3f} "
          f"| max_audio_sec={args.max_audio_sec}")

    train_ds = GrammarDataset(train_df, train_audio, transcripts, tokenizer, args.max_audio_sec, True, args.seed)
    val_ds = GrammarDataset(val_df, train_audio, transcripts, tokenizer, args.max_audio_sec, False, args.seed)
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, args.seed, tokenizer.pad_token_id)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, args.seed, tokenizer.pad_token_id)

    model = build_model(args, init_score=train_mean).to(device)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: frozen={n_frozen:,}  trainable={n_train:,}")

    groups = build_param_groups(model, args.lr_seq, args.lr_head, args.weight_decay)
    optimizer = torch.optim.AdamW([{k: g[k] for k in ("params", "lr", "weight_decay")} for g in groups])
    print("optimizer parameter groups (AdamW):")
    for i, (g, og) in enumerate(zip(groups, optimizer.param_groups)):
        print(f"  [{i}] {g['name']:<14} lr={og['lr']:.1e}  weight_decay={og['weight_decay']:.2f}  "
              f"tensors={len(g['params']):>3}  params={sum(p.numel() for p in g['params']):>9,}")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(args.warmup_ratio * total_steps)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, warmup_steps))
    print(f"schedule: {total_steps} optimizer steps ({steps_per_epoch}/epoch), {warmup_steps} warmup, cosine to 0")
    print(f"loss = {args.w_l1} * L1 + {args.w_mse} * MSE")

    trainable = [p for p in model.parameters() if p.requires_grad]
    best_rmse, history, aug_log = float("inf"), [], {}
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        t0 = time.time()
        sums = {"l1": 0.0, "mse": 0.0, "total": 0.0}
        n_seen, grad_norms, draws = 0, [], []
        for step, batch in enumerate(train_loader, 1):
            b = to_device(batch, device)
            pred = model(b["wav"], b["wav_lens"], b["input_ids"], b["attention_mask"])["pred"]
            l1 = F.l1_loss(pred, b["labels"])
            mse = F.mse_loss(pred, b["labels"])
            loss = args.w_l1 * l1 + args.w_mse * mse
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}: {float(loss.detach())}")
            used_lr = [g["lr"] for g in optimizer.param_groups]  # the LR this step is taken with
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norms.append(float(torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)))
            optimizer.step()
            scheduler.step()  # once per optimiser step
            bs = len(batch["ids"])
            n_seen += bs
            for k, v in (("l1", l1), ("mse", mse), ("total", loss)):
                sums[k] += float(v.detach()) * bs
            draws += [[int(i), g, s] for i, g, s in zip(batch["idx"], batch["gain_db"].tolist(),
                                                         batch["snr_db"].tolist())]
            if step % args.log_every == 0 or step == steps_per_epoch:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch}  loss={float(loss.detach()):.4f}  "
                      f"grad_norm={grad_norms[-1]:.3f}  lr_seq={used_lr[0]:.2e}  lr_head={used_lr[2]:.2e}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        train_loss = {k: v / n_seen for k, v in sums.items()}
        val_ids, val_pred, val_true = predict(model, val_loader, device)
        val = regression_metrics(val_true, val_pred)
        n_unique = len({(round(g, 9), round(s, 9)) for _, g, s in draws})
        aug_log[epoch] = draws
        print(f"epoch {epoch}/{args.epochs} | train L1={train_loss['l1']:.4f} MSE={train_loss['mse']:.4f} "
              f"total={train_loss['total']:.4f} | grad_norm mean={np.mean(grad_norms):.3f} "
              f"max={np.max(grad_norms):.3f} | val Pearson={val['pearson']:.4f} RMSE={val['rmse']:.4f} | "
              f"aug draws unique {n_unique}/{len(draws)} | {time.time() - t0:.0f}s", flush=True)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_loss.items()},
                        "grad_norm_mean": float(np.mean(grad_norms)), **{f"val_{k}": v for k, v in val.items()}})
        ckpt = {"model": trainable_state_dict(model), "args": vars(args), "epoch": epoch, "val": val,
                "train_mean": train_mean, "history": history}
        torch.save(ckpt, out_dir / "last.pt")
        if val["rmse"] < best_rmse:
            best_rmse = val["rmse"]
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  saved checkpoint {out_dir / 'best.pt'} (val RMSE {best_rmse:.4f})")
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    (out_dir / "aug_draws.json").write_text(json.dumps(aug_log))
    print(f"done. best val RMSE {best_rmse:.4f}; checkpoints in {out_dir}")


if __name__ == "__main__":
    main(get_args())
