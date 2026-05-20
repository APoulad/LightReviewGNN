"""
Standalone evaluation/scoring for trained LightGNN models.

Loads a trained model checkpoint, runs inference on the test set,
and reports Recall@K and NDCG@K metrics.

Usage:
  # Evaluate a teacher model:
  python evaluate.py --data_dir ../Codex/runs/amazon2018_movies_minilm_l12_edges \
      --checkpoint path/to/tea_ckpts.mod --model_type teacher --gpu 0

  # Evaluate a student (pruned) model:
  python evaluate.py --data_dir ../Codex/runs/amazon2018_movies_minilm_l12_edges \
      --checkpoint path/to/fnl_student_ckpts.mod --model_type student --gpu 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    import glob as glob_module

    parser = argparse.ArgumentParser(description="Evaluate a trained LightGNN model")
    parser.add_argument("--data_dir", required=True, help="Path to NPZ dataset directory")
    parser.add_argument("--checkpoint", required=True, help="Path to .mod checkpoint file")
    parser.add_argument("--model_type", choices=["teacher", "student", "intermediate"], default="student",
                        help="Model architecture type")
    parser.add_argument("--gpu", default="0", help="GPU device index")
    parser.add_argument("--latdim", type=int, default=64, help="Embedding dimension used during training")
    parser.add_argument("--gnn_layer", type=int, default=2, help="GNN layers used during training")
    parser.add_argument("--topk", type=int, nargs="+", default=[20], help="K values for metrics")
    parser.add_argument("--batch", type=int, default=4096, help="Batch size (for data loading)")
    parser.add_argument("--tst_bat", type=int, default=64, help="Test batch size")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output_json", type=str, default="", help="Save metrics to JSON file")
    parser.add_argument("--verbose", action="store_true", default=False, help="Print debug diagnostics")

    args, extras = parser.parse_known_args()

    candidates = [args.checkpoint] + [e for e in extras if e.endswith(".mod")]
    resolved = []
    for c in candidates:
        if any(ch in c for ch in "*?["):
            resolved.extend(sorted(glob_module.glob(c)))
        else:
            resolved.append(c)

    if not resolved:
        parser.error(f"No checkpoint files found for: {args.checkpoint}")

    args.checkpoint = resolved[0]
    return args


def set_lightgnn_args(eval_args: argparse.Namespace) -> None:
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = eval_args.gpu

    sys.argv = [
        "evaluate.py",
        "--dataset", "amazon",
        "--data_dir", eval_args.data_dir,
        "--gpu", eval_args.gpu,
        "--latdim", str(eval_args.latdim),
        "--gnn_layer", str(eval_args.gnn_layer),
        "--topk", str(eval_args.topk[0]),
        "--batch", str(eval_args.batch),
        "--tstBat", str(eval_args.tst_bat),
        "--seed", str(eval_args.seed),
        "--tstEpoch", "1",
        "--mask_epoch", "1",
        "--fix_epoch", "1",
        "--train_middle_model", str(eval_args.model_type == "intermediate"),
        "--distill_from_middle_model", str(eval_args.model_type != "intermediate"),
        "--distill_from_teacher_model", str(eval_args.model_type == "intermediate"),
        "--adj_aug", str(eval_args.model_type == "intermediate"),
        "--adj_aug_layer", "1",
        "--adj_aug_sample", "True",
        "--adj_aug_sample_ratio", "0.9",
    ]


def compute_metrics(
    top_locs: np.ndarray,
    tst_locs: list,
    bat_ids: torch.Tensor,
    topk: int,
) -> tuple[float, float, float]:
    recall_total = 0.0
    ndcg_total = 0.0
    hit_total = 0.0
    for i in range(len(bat_ids)):
        uid = int(bat_ids[i])
        preds = list(top_locs[i][:topk])
        truths = tst_locs[uid]
        if truths is None or len(truths) == 0:
            continue
        tst_num = len(truths)
        max_dcg = float(np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tst_num, topk))]))
        recall = dcg = 0.0
        for val in truths:
            if val in preds:
                recall += 1.0
                dcg += float(np.reciprocal(np.log2(preds.index(val) + 2)))
        recall_total += recall / tst_num
        ndcg_total += dcg / max_dcg if max_dcg > 0 else 0.0
        hit_total += 1.0 if recall > 0 else 0.0
    return recall_total, ndcg_total, hit_total


def main() -> None:
    eval_args = parse_args()
    set_lightgnn_args(eval_args)

    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))

    from DataHandler import DataHandler
    from Params import args
    from Model import LightGCN, LightGCN_sp

    print(f"Loading data from: {eval_args.data_dir}")
    handler = DataHandler()
    handler.LoadData()
    print(f"  Users: {args.user}, Items: {args.item}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if eval_args.model_type == "teacher":
        model = LightGCN(handler.review_graph).to(device)
        adj = handler.adj_tea
    else:
        adj_to_use = handler.adj_closure if eval_args.model_type == "intermediate" else handler.adj_stu
        model = LightGCN_sp(adj_to_use, handler.review_graph).to(device)
        adj = adj_to_use

    ckp_path = Path(eval_args.checkpoint)
    if not ckp_path.exists():
        print(f"ERROR: Checkpoint not found: {ckp_path}")
        sys.exit(1)

    print(f"Loading checkpoint: {ckp_path}")
    checkpoint = torch.load(ckp_path, map_location=device, weights_only=False)
    loaded_model = checkpoint.get("model", checkpoint)

    if hasattr(loaded_model, "student") or hasattr(loaded_model, "teacher"):
        sub_attr = {"teacher": "teacher", "student": "student", "intermediate": "middle_teacher"}
        attr = sub_attr[eval_args.model_type]
        if not hasattr(loaded_model, attr):
            print(f"ERROR: Model wrapper has no .{attr} attribute for model_type={eval_args.model_type}")
            sys.exit(1)
        loaded_model = getattr(loaded_model, attr)
        print(f"  Extracted .{attr} from Model wrapper")

    if hasattr(loaded_model, "state_dict"):
        state = loaded_model.state_dict()
    else:
        state = loaded_model
    missing_keys, unexpected_keys = model.load_state_dict(state, strict=False)
    if missing_keys:
        print(f"  WARNING: {len(missing_keys)} missing keys (weights not loaded):")
        for k in missing_keys[:10]:
            target_shape = model.state_dict().get(k)
            print(f"    - {k}: target_shape={list(target_shape.shape) if target_shape is not None else 'N/A'}"
                  f"  src_shape={list(state[k].shape) if k in state else 'N/A'}")
        if len(missing_keys) > 10:
            print(f"    ... and {len(missing_keys) - 10} more")
    if unexpected_keys:
        print(f"  WARNING: {len(unexpected_keys)} unexpected keys (in checkpoint but not in model):")
        for k in unexpected_keys[:10]:
            print(f"    - {k}: shape={list(state[k].shape)}")
        if len(unexpected_keys) > 10:
            print(f"    ... and {len(unexpected_keys) - 10} more")
    if not missing_keys and not unexpected_keys:
        print(f"  All {len(state)} state dict keys matched OK")

    if eval_args.verbose:
        for mask_name in ["adj_mask1_train", "adj_mask2_fixed", "emb_mask2_fixed"]:
            if hasattr(model, mask_name):
                m = getattr(model, mask_name)
                m_sum = m.sum().item()
                m_numel = m.numel()
                print(f"  [DEBUG] {mask_name}: sum={m_sum:.1f}, numel={m_numel}, mean={m_sum/max(m_numel,1):.6f}, "
                      f"min={m.min().item():.4f}, max={m.max().item():.4f}")
        if hasattr(model, "uEmbeds"):
            print(f"  [DEBUG] uEmbeds: norm={model.uEmbeds.norm().item():.4f}, "
                  f"mean={model.uEmbeds.mean().item():.6f}, std={model.uEmbeds.std().item():.6f}")
        if hasattr(model, "iEmbeds"):
            print(f"  [DEBUG] iEmbeds: norm={model.iEmbeds.norm().item():.4f}, "
                  f"mean={model.iEmbeds.mean().item():.6f}, std={model.iEmbeds.std().item():.6f}")
        if hasattr(model, "reviewProj") and model.reviewProj is not None:
            w = model.reviewProj.weight
            print(f"  [DEBUG] reviewProj.weight: norm={w.norm().item():.4f}, "
                  f"mean={w.mean().item():.6f}, std={w.std().item():.6f}")
    model.eval()

    if eval_args.verbose:
        with torch.no_grad():
            uEmb, iEmb = model.forward(adj)
            print(f"  [DEBUG] forward uEmb: shape={list(uEmb.shape)}, norm={uEmb.norm().item():.4f}, "
                  f"std={uEmb.std().item():.6f}")
            print(f"  [DEBUG] forward iEmb: shape={list(iEmb.shape)}, norm={iEmb.norm().item():.4f}, "
                  f"std={iEmb.std().item():.6f}")
            sample_users = torch.arange(min(5, uEmb.shape[0]), device=device)
            dots = uEmb[sample_users] @ iEmb.T
            print(f"  [DEBUG] Sample dot products (first 5 users x all items): "
                  f"min={dots.min().item():.4f}, max={dots.max().item():.4f}, "
                  f"mean={dots.mean().item():.6f}, std={dots.std().item():.6f}")

    print(f"\nRunning evaluation (top-K: {eval_args.topk})...")
    tst_loader = handler.tstLoader
    num_users = len(tst_loader.dataset.tstUsrs)
    topk = max(eval_args.topk)

    # Debug: check prediction score distribution on first batch
    debug_preds_done = False

    totals = {k: {"recall": 0.0, "ndcg": 0.0, "hit": 0.0} for k in eval_args.topk}
    steps = 0

    with torch.no_grad():
        for usr, trn_mask in tst_loader:
            usr = usr.long().to(device)
            trn_mask = trn_mask.to(device)
            all_preds = model.testPred(usr, trn_mask, adj)

            if not debug_preds_done:
                debug_preds_done = True
                if eval_args.verbose:
                    p = all_preds.cpu()
                    print(f"  [DEBUG] First batch preds: shape={p.shape}, "
                          f"min={p.min().item():.4f}, max={p.max().item():.4f}, "
                          f"mean={p.mean().item():.6f}, std={p.std().item():.6f}")
                    active = (p > -1e7).float().mean().item()
                    print(f"  [DEBUG] Fraction of items NOT masked by trnMask: {active:.4f}")
                    top5_vals, top5_idx = torch.topk(p[0], 5)
                    print(f"  [DEBUG] First user top-5 scores: {top5_vals.tolist()}")
                    print(f"  [DEBUG] First user top-5 indices: {top5_idx.tolist()}")

            _, top_locs = torch.topk(all_preds, topk)
            top_np = top_locs.cpu().numpy()
            for k in eval_args.topk:
                recall, ndcg, hit = compute_metrics(
                    top_np,
                    tst_loader.dataset.tstLocs,
                    usr,
                    k,
                )
                totals[k]["recall"] += recall
                totals[k]["ndcg"] += ndcg
                totals[k]["hit"] += hit
            steps += 1

    metrics = {}
    for k in eval_args.topk:
        metrics[f"recall@{k}"] = round(totals[k]["recall"] / max(num_users, 1), 6)
        metrics[f"ndcg@{k}"] = round(totals[k]["ndcg"] / max(num_users, 1), 6)
        metrics[f"hit@{k}"] = round(totals[k]["hit"] / max(num_users, 1), 6)

    print(f"\nEvaluation Results:")
    for key, val in metrics.items():
        print(f"  {key}: {val:.6f}")

    if eval_args.output_json:
        out_path = Path(eval_args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"\nMetrics saved to: {out_path}")


if __name__ == "__main__":
    main()
