# Spoken Grammar Scoring (SHL assignment)

PyTorch pipeline that scores the grammar of spoken English on a 1–5 scale from an audio clip and its
transcript. It runs on CPU; CUDA is used automatically if present.

| file | what it is |
|---|---|
| `train.py` | everything needed for training: audio decoding, Whisper transcripts (cached), dataset + augmentation, model, optimizer/schedule, training loop, checkpointing |
| `test.py` | inference: loads a checkpoint, prints Pearson/RMSE when labels exist, writes `preds.csv` in the original file order |
| `checks/verify.py` | evidence script: PASS/FAIL checks for every non-obvious requirement, with counter-examples |
| `transcripts.json` | cached Whisper-small transcripts with word timestamps for all 100 clips (so `test.py` never needs ASR) |
| `logs/` | captured output: CPU training run, verification run, transcription, test run |
| `runs/cpu/best.pt` | checkpoint (trainable weights only, ~10 MB; the frozen encoders are re-loaded from Hugging Face) |
| `preds.csv` | predictions for the 32 test clips |

## Run

```bash
pip install -r requirements.txt
# put the dataset at data/dataset/{audios,csvs}  (unzip "dataset 1.zip" into data/)
python train.py --device cpu --num_workers 2 --epochs 3 --out_dir runs/cpu      # CPU training
python test.py --checkpoint runs/cpu/best.pt                                    # test.csv -> preds.csv
python test.py --checkpoint runs/cpu/best.pt --csv runs/cpu/val_split.csv \
               --audio_dir data/dataset/audios/train --out preds_val.csv        # labelled hold-out -> metrics
python checks/verify.py                                                         # verification evidence
```

Every hyper-parameter is a CLI flag (`python train.py -h`), including `--w_l1`, `--w_mse`, `--lr_seq`,
`--lr_head`, `--max_audio_sec`, `--num_workers` and `--seed`.

## What the data actually looks like (checked; parts of the brief do not hold)

* **68 labelled training clips, 32 unlabelled test clips.** `test.csv` has no `label` column, so test-set
  Pearson/RMSE cannot be computed. `test.py` prints the metrics whenever labels exist (e.g. on the
  validation split) and leaves `true_score` empty otherwise.
* **The labels are half-points** (1.0, 1.5, …, 5.0), not integers. They are skewed: mean 2.85, 25 of the
  68 are 3.0, and only 7 are 4.0 or above.
* **The "mono 16 kHz .wav" files are not.** 25 of the 100 are MP4/AAC files renamed to `.wav`. The RIFF
  ones are at 8, 16, 22.05, 44.1 or 48 kHz, and 9 are stereo. Durations run from 24 to 61 s. Everything is
  decoded with PyAV (bundled FFmpeg) and resampled and down-mixed to 16 kHz mono in one code path.
  torchaudio is not used: the installed torchaudio 2.11 does not match torch 2.13, and it needs a separate
  FFmpeg/torchcodec install to read AAC.
* **There are no transcripts.** Every clip is transcribed once with `openai/whisper-small` (word
  timestamps, English) and cached in `transcripts.json`. Because training truncates the audio to
  `--max_audio_sec`, the dataset keeps only the words that start inside that window. That way the text
  stream and the cross-attention never refer to speech the audio stream cannot hear.
* **Ids are not unique across splits.** `audio_160` appears in both `train.csv` and `test.csv`, and the
  two are *different recordings* (45 s RIFF and 60 s AAC). Transcripts are therefore keyed
  `"<split>/<id>"`. A first version keyed by bare id quietly gave the training clip the test clip's
  transcript; `verify.py` caught it.
* **The raw Whisper output needs cleaning, or it invents grammar errors.** The raw output is kept in
  `transcripts.json`, and `transcript_for_window()` cleans it every time it is used. That cleaning has
  three steps, each tuned on the data so genuine disfluencies survive. Real stutters such as "for my for
  my for my brother" (`audio_104`), "which which" and "I I I" are grammar signal and must stay.
  1. **Chunk-seam duplicates** (`drop_chunk_overlaps`). The ASR pipeline decodes overlapping 30 s windows
     and stitches them together. In 10 of the 100 clips the stitch failed: timestamps jump back to a window
     start (e.g. 49.0 s → 40.0 s), about 10 s of speech is transcribed twice, and a fake "and and" appears
     at the seam. A grammar model reads that as the speaker repeating 15 words. The fix keeps only words
     that move forward in time.
  2. **Zero-duration hallucinations** (`drop_frozen_runs`). Ten words cannot be spoken in zero seconds.
     Every run of 10 or more words sharing one timestamp is invented. Examples: "Thank you for watching.
     I'll see you in the next video."; a 369-word loop in `audio_274`, all stamped 29.98 s, *inside* the
     30 s training window. Genuine words whose timestamps Whisper failed to align come in runs of at most
     8, so they are kept.
  3. **Loops** (`collapse_repeats`). A 2–15-word phrase repeated four or more times, or a single word
     repeated six or more times ("Bye. Bye. Bye. …"), is kept once.

  After cleaning, the fastest transcript runs at 2.96 words per second (raw: 8.28), and no timestamps run
  backwards. Doubled words no longer cluster at the 45–50 s stitch point (29 before, 5 genuine ones after).
* **Each cached transcript is tied to its audio file's content (sha1).** The cache key is
  `"<split>/<id>"`, so without the fingerprint, running `test.py` on a new data set that reuses names
  like `test/audio_99` would quietly score the new audio with *our* old transcripts. Now any clip whose
  file has changed is re-transcribed.
* **Clipping uses each clip's own peak as the ceiling.** Four AAC training clips decode with peaks just
  above 1.0 (up to 1.068). Clipping at a flat [-1, 1] distorted them even at 0 dB gain, which
  validation and test audio never get. The ceiling is now max(1.0, the clip's original peak).

## Model

```
wav ─► wav2vec2-base (frozen, 13 hidden states) ─► softmax layer mix ─► Linear→d ─► TransformerEncoderLayer(4 heads, key-padding mask) ─► masked attention pool ─► a
                                                                                         └──────────── frame sequence ─────────────┐
text ─► BERT-base-uncased (frozen, 13 hidden states) ─► softmax layer mix ─► Linear→d ─► BiGRU (packed) ─► [masked mean ‖ masked max] ─► Linear→d ─► t
                                                                                         └─ token sequence ─► cross-attn(Q=text, K/V=audio, audio key-padding mask) ─► +residual ─► LayerNorm ─► masked mean ─► c
[a ‖ t ‖ c] ─► Linear(3d→3d) ─► view(B,3,d) ─► softmax over the 3 sources (per dimension) ─► Σ w·{a,t,c} ─► MLP ─► 1 + 4·sigmoid(z)
```

`d = 256`. Frozen parameters: 203.9 M. Trainable parameters: 2.5 M.

* **Keeping predictions in 1–5:** `pred = 1 + 4·sigmoid(z)`. The bound holds by construction and gradients
  never become exactly zero, unlike `clamp`, which gives zero gradient to every out-of-range prediction.
  The final bias is initialised so the first prediction equals the training-label mean.
* **Each clip is encoded on its own by wav2vec2.** wav2vec2-base normalises its first convolution with
  GroupNorm over *time*, so zero-padding inside a batch changes the features of the real frames.
  `verify.py` measures this. Hugging Face also advises against passing an `attention_mask` to this
  checkpoint (`return_attention_mask=False`). Encoding per clip at its true length avoids the leak and
  wastes no compute on padding. Padding and masks start after the encoder.
* **The frozen encoders are forced into `eval()` inside the model's `train()`.** Otherwise BERT dropout,
  wav2vec2 LayerDrop and wav2vec2's built-in SpecAugment time masking (`mask_time_prob=0.05`) would
  randomly change the "frozen" features at every step.
* **The BiGRU runs on packed sequences** (`enforce_sorted=False`, `total_length=T`), so padding reaches
  neither direction. `verify.py` shows that without packing, the backward direction does see the pads.
* Padded Transformer outputs are zeroed before pooling and before cross-attention. Masked max uses `-inf`
  fill, and masked mean divides by the true length.

## Data pipeline

`GrammarDataset.__getitem__` reads the clip from disk, truncates it to the first `--max_audio_sec`
seconds, applies the training-only augmentation, then the pre-processing (wav2vec2's per-utterance
zero-mean / unit-variance normalisation, identical to `Wav2Vec2FeatureExtractor`). The validation and
test datasets are built with `train=False`, which switches augmentation off.

* **Augmentation:** a random gain of ±6 dB, then Gaussian noise at an SNR drawn from 15–30 dB, measured
  against the signal's power. After the gain, the signal is clipped at the recording's ceiling,
  max(1.0, the clip's original peak). Without that clip the gain would be a **mathematical no-op**, because
  the per-utterance normalisation divides the scale back out (`verify.py` demonstrates this). With the
  clip, a +3 dB gain saturates 30 of the 68 training clips, and +6 dB saturates 45.
* **Worker-safe, reproducible randomness:** each sample's RNG is
  `np.random.default_rng([seed, epoch, sample_index])`. The draws depend only on (seed, epoch, sample),
  never on which worker or process handles the sample. So with `--num_workers 2` the workers cannot repeat
  each other's draws, and a fixed seed reproduces the run for any worker count. The shuffle order comes
  from a seeded `torch.Generator`, and `worker_init_fn` also seeds each worker's global RNGs.
* The batch collator zero-pads audio and token sequences and returns the true lengths. Masks are built
  from those lengths, so clips of different durations can share a batch safely.
* **Validation split:** a seeded, stratified 80/20 hold-out of `train.csv` (55 / 13 clips), stratified on
  score bins ≤2.5 / 3–3.5 / ≥4. The split is saved to `runs/<run>/{train,val}_split.csv`.

## Training

* **Loss** = `w_l1·L1 + w_mse·MSE`, with defaults `--w_l1 1 --w_mse 1`. The gradient of `w_l1·|e|` is
  constant while that of `w_mse·e²` grows as 2·w_mse·|e|. They cross at |e| = w_l1 / (2·w_mse) = **0.5,
  which is exactly the label resolution**. Errors smaller than half a scoring step are handled robustly,
  like L1, which suits noisy rater labels. Larger errors are penalised quadratically, in line with the
  RMSE metric. All three terms are printed every epoch.
* **AdamW, 4 parameter groups**: {sequence layers, scalars/gate/head} × {weight decay 0.01, no decay}.
  Biases, LayerNorm parameters and the layer-weight scalars get no decay. The groups are printed at start-up.
* **Learning rates:** `--lr_seq 1e-4` for the projections, the Transformer layer, the attention pool, the
  BiGRU and the cross-attention. These layers are *randomly initialised*, not pretrained. The suggested
  1e-5 is a fine-tuning rate for pretrained weights and would barely move them in the ~40–70 optimizer
  steps this dataset allows. 1e-4 with warmup is the usual from-scratch rate for small Transformers and
  GRUs. `--lr_head 1e-3` is for the layer-weight scalars, the gate and the MLP head. They are few, low-risk
  parameters, and the softmax layer logits start at 0 (a uniform mix), so they need a larger rate to move
  at all in so few steps.
* **Schedule:** linear warmup over 10 % of optimizer steps, then cosine decay to 0 (`LambdaLR`), stepped
  once per optimizer step. Gradients are clipped at a norm of 1.0, and the mean pre-clip gradient norm is
  printed every epoch.
* **Metrics:** Pearson r and RMSE over the *whole* validation set, from all predictions concatenated, not
  averaged per batch. Each epoch saves `last.pt`, plus `best.pt` (lowest validation RMSE), containing only
  the trainable weights, the args and the split.

## Results (CPU run, `logs/train_cpu.txt`)

`python train.py --device cpu --num_workers 2 --epochs 3 --out_dir runs/cpu` took about 2–4 minutes per epoch
on a laptop CPU (`max_audio_sec=30`, batch size 4, 14 optimizer steps per epoch, 4 of them warmup).

| epoch | train L1 | train MSE | train total | mean pre-clip grad norm | val Pearson | val RMSE |
|---|---|---|---|---|---|---|
| 1 | 0.6172 | 0.7053 | 1.3226 | 7.64 | 0.6173 | 0.6055 |
| 2 | 0.5658 | 0.6084 | 1.1742 | 8.72 | 0.6312 | 0.5817 |
| 3 | 0.5290 | 0.5085 | 1.0375 | 10.69 | 0.6441 | **0.5633** |

* **Baseline:** always predicting the training mean scores RMSE 0.690 on the same 13 validation clips
  (Pearson undefined), so the model does learn something.
* **Checkpoint round trip:** `test.py` on `runs/cpu/val_split.csv` reproduces the epoch-3 numbers exactly
  (Pearson 0.6441, RMSE 0.5633; `logs/test_val.txt`).
* **Test set:** `preds.csv` holds 32 predictions in `test.csv` order (`logs/test.txt`). The test labels
  were not provided, so no test metrics exist.
* **Predictions are compressed toward the mean** (range 2.4–3.5 for labels spanning 1–5). That is
  expected after 3 epochs on 55 skewed clips; more epochs and more data would widen it.

With 55 training clips, 13 validation clips and 3 epochs, these numbers show that the pipeline trains
end to end. They are not a reliable estimate of model quality: a 13-clip Pearson r carries a very wide
confidence interval.

## Verification (`logs/verify.txt`)

`python checks/verify.py` → **48/48 checks pass**. Each design claim is tested directly, and where
it is cheap the failure it prevents is shown too:

* **Decoding:** all 100 files decode to finite float32 mono at 16 kHz. The decoded length matches the
  RIFF header to within 0.1 ms. Resampling and down-mixing match an independent scipy reference
  (correlation 1.00000). The normalisation equals `Wav2Vec2FeatureExtractor` exactly.
* **Augmentation:** the measured SNR equals the drawn SNR (16.65 vs 16.67 dB). Gain without clipping
  changes the normalised signal by at most 2e-3 (why we clip). A 0 dB gain leaves a clip that decodes
  with a peak of 1.068 untouched. Validation and test samples are un-augmented and bit-identical across
  reads.
* **Worker RNG:** with `num_workers=2`, all draws in an epoch are distinct. Reruns are identical.
  `num_workers=0` and `num_workers=2` give identical draws, a new epoch gives new draws, and a new seed
  gives a new shuffle and new draws. The training log also prints `aug draws unique 55/55` every epoch.
* **Masking:** a clip alone and the same clip inside a padded batch give the same a, t, c and prediction
  (differences ≤ 7e-7). Garbage in the padded audio does not change predictions. The packed BiGRU equals
  the unpadded GRU. *Counter-example:* without packing, the backward direction differs by 0.09.
* **Frozen encoders:** *Counter-example:* zero-padding changes wav2vec2-base's real frames by up to 4.9,
  which is why each clip is encoded alone. *Counter-example:* wav2vec2 in train mode is stochastic (up to
  6.0 between two calls), which is why the encoders are pinned to eval mode. Encoders get no gradients and
  their weights do not change. Every trainable tensor gets a gradient.
* **Fusion and head:** gates sum to 1 over the sources for every dimension, and outputs stay in [1, 5].
* **Optimizer:** 4 groups, each trainable tensor in exactly one. No-decay holds exactly the 1-D tensors
  (biases, LayerNorm, layer scalars). The schedule rises linearly to the peak, then falls by cosine to
  about 0.
* **Metrics:** Pearson and RMSE match `scipy.stats.pearsonr` and a direct computation. Constant
  predictions give NaN Pearson instead of a crash.
* **Transcripts:** each clip has its own transcript, `audio_160` included, and every cache entry's sha1
  matches its audio file. A name reused with different audio triggers re-transcription. Each cleaning
  rule is tested on synthetic cases and on the real transcripts:
  - Timestamps run backwards in 10 raw transcripts and in none after cleaning.
  - The longest zero-duration run drops from 369 words to 8.
  - Loops collapse, while real stutters ("I I I", "for my for my for my") stay.
  - Every cleaned transcript runs below 3.5 words per second.

Issues found by checking, then fixed. A first draft of the code would have run with every one of them,
without an error:
1. The MP4/AAC files and mixed sample rates.
2. Whisper hallucination loops in 5 transcripts.
3. The `audio_160` id collision across splits, which gave a training clip the wrong text.
4. A de-looping rule that at first removed a genuine stutter.
5. A **second review pass for silent bugs** found Whisper's chunk-seam duplicates in 10 transcripts.
6. The same pass found zero-duration hallucinations, including a 369-word loop inside the training window.
7. The same pass found one-word loops that slipped past the 2-word minimum.
8. The same pass found a transcript cache that would trust a reused file name.
9. The same pass found train-only clipping of 4 clips that decode slightly above 1.0.

The training run before fixes 2 and 3 is kept in `logs/train_cpu_before_transcript_fix.txt`. The runs
from earlier commits are in the git history.

## Use of AI tools

This was built with Claude Code (Claude Opus 5.5). It read the brief, inspected the dataset before
writing any code (which found the MP4/AAC files, mixed sample rates, missing transcripts and half-point
labels), and then wrote the code and the checks. Every claim above is backed by a check in
`checks/verify.py` or by a captured log in `logs/`. Several design decisions came from checking rather
than from first drafts:
per-clip wav2vec2 encoding (the GroupNorm leak was measured), the clip after the gain (the no-op was
proven), fp16 batched Whisper (fp32 unbatched was measured at ~22 s per clip, too slow), and pinning the
encoders to eval mode (the train-mode stochasticity was measured).

The exported Claude Code session (the full conversation, including the tool calls and their outputs) is
in `ai_session/claude_code_session.zip`.
