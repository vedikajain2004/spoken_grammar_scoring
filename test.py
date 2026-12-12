"""
test.py - inference with a checkpoint saved by train.py.

    python test.py                                    # unlabelled test.csv -> preds.csv
    python test.py --csv runs/default/val_split.csv --audio_dir data/dataset/audios/train --out preds_val.csv

Loads the checkpoint, rebuilds the exact architecture from train.py (same code, same args), predicts in
the original CSV order and writes preds.csv (filename, true_score, pred_score). Pearson / RMSE are printed
whenever the CSV has a `label` column (the provided test.csv has none, so true_score is left empty).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from train import (ENCODER_PREFIXES, ROOT, GrammarDataset, build_model, clip_paths, ensure_transcripts,
                   make_loader, predict, regression_metrics, resolve_device, set_seed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=str(ROOT / "runs" / "default" / "best.pt"))
    p.add_argument("--csv", default=str(ROOT / "data" / "dataset" / "csvs" / "test.csv"))
    p.add_argument("--audio_dir", default=str(ROOT / "data" / "dataset" / "audios" / "test"))
    p.add_argument("--transcripts", default=str(ROOT / "transcripts.json"))
    p.add_argument("--out", default=str(ROOT / "preds.csv"))
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    targs = argparse.Namespace(**ckpt["args"])
    set_seed(targs.seed)
    device = resolve_device(a.device)
    print(f"checkpoint {a.checkpoint} (epoch {ckpt['epoch']}, val {ckpt['val']}) | device={device} "
          f"| max_audio_sec={targs.max_audio_sec}")

    df = pd.read_csv(a.csv)
    transcripts = ensure_transcripts(clip_paths(a.csv, a.audio_dir), a.transcripts, targs.asr_model)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(targs.text_model)
    ds = GrammarDataset(df, a.audio_dir, transcripts, tokenizer, targs.max_audio_sec, train=False, seed=targs.seed)
    loader = make_loader(ds, a.batch_size, False, a.num_workers, targs.seed, tokenizer.pad_token_id)

    model = build_model(targs, init_score=ckpt["train_mean"])
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    assert not unexpected, f"unexpected keys in checkpoint: {unexpected}"
    assert all(k.startswith(ENCODER_PREFIXES) for k in missing), "a trainable weight is missing from the checkpoint"
    model.to(device)
    print(f"loaded {len(ckpt['model'])} trainable tensors; {len(missing)} frozen encoder tensors from pretrained")

    t0 = time.time()
    ids, preds, labels = predict(model, loader, device)
    assert ids == df["filename"].astype(str).tolist(), "predictions are not in the original file order"
    print(f"predicted {len(ids)} clips in {time.time() - t0:.0f}s; pred range [{preds.min():.3f}, {preds.max():.3f}]")

    has_labels = "label" in df.columns
    out = pd.DataFrame({"filename": ids, "true_score": df["label"] if has_labels else np.nan,
                        "pred_score": np.round(preds, 4)})
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}")

    if has_labels:
        m = regression_metrics(labels, preds)
        y, yhat = torch.tensor(labels), torch.tensor(preds)
        print(f"L1={float(F.l1_loss(yhat, y)):.4f}  MSE={float(F.mse_loss(yhat, y)):.4f}  "
              f"Pearson={m['pearson']:.4f}  RMSE={m['rmse']:.4f}  (n={len(labels)})")
    else:
        print("no `label` column in this CSV -> Pearson/RMSE cannot be computed; true_score left empty")


if __name__ == "__main__":
    main()
