"""
Analyze LightReviewGnn training results.
Reads .his files and log files from a run directory, generates plots,
and prints a summary table of best metrics across stages.

Usage: python analyze_results.py ../runs/lrg_ama13_tools_seed12_v3
"""

import sys
import pickle
import re
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_his(his_path):
    """Load a .his pickle file. Returns dict of metric->list or None."""
    with open(his_path, "rb") as f:
        return pickle.load(f)


def parse_best_from_log(log_path):
    """Parse the final 'Best results' summary block from a log file."""
    best = {}
    if not log_path.exists():
        return best
    lines = log_path.read_text(errors="replace").splitlines()
    in_best = False
    for line in lines:
        if "Best results for now" in line:
            in_best = True
            continue
        if in_best:
            m = re.match(
                r"(Best for Global|Best with Edge Weights|2nd Best with Edge Weights|"
                r"Best without Edge Weights|2nd Best without Edge Weights),?\s*"
                r"Recall:\[([\d.]+)\].*?NDCG:\[([\d.]+)\].*?"
                r"PRN:\[(\d+)\].*?"
                r"Adj:\[([\d.]+)%\].*?Emb:\[([\d.]+)%\]",
                line,
            )
            if m:
                key = m.group(1)
                best[key] = {
                    "recall": float(m.group(2)),
                    "ndcg": float(m.group(3)),
                    "prn": int(m.group(4)),
                    "adj_spar": float(m.group(5)),
                    "emb_spar": float(m.group(6)),
                }
    return best


def plot_stage_metrics(his_files, stage_name, out_dir):
    """Plot training/test metrics for a stage from .his files."""
    if not his_files:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{stage_name} - Training Metrics", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors
    ax_loss, ax_recall, ax_ndcg, ax_hit = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for i, (label, his_path) in enumerate(sorted(his_files.items())):
        data = load_his(his_path)
        if not data:
            continue
        c = colors[i % len(colors)]
        x_epochs = list(range(1, len(data.get("TestRecall", [])) + 1))
        if not x_epochs:
            continue
        # Plot test metrics
        if "TestRecall" in data and len(data["TestRecall"]) == len(x_epochs):
            ax_recall.plot(x_epochs, data["TestRecall"], color=c, alpha=0.7, linewidth=1)
        if "TestNDCG" in data and len(data["TestNDCG"]) == len(x_epochs):
            ax_ndcg.plot(x_epochs, data["TestNDCG"], color=c, alpha=0.7, linewidth=1)
        if "TestHit" in data and len(data["TestHit"]) == len(x_epochs):
            ax_hit.plot(x_epochs, data["TestHit"], color=c, alpha=0.7, linewidth=1)
        if "TrainLoss" in data and len(data["TrainLoss"]) == len(x_epochs):
            ax_loss.plot(x_epochs, data["TrainLoss"], color=c, alpha=0.7, linewidth=1, label=label)

    ax_loss.set_title("Train Loss")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=6, loc="upper right")
    ax_loss.grid(True, alpha=0.3)

    ax_recall.set_title("Test Recall@20")
    ax_recall.set_ylabel("Recall")
    ax_recall.grid(True, alpha=0.3)

    ax_ndcg.set_title("Test NDCG@20")
    ax_ndcg.set_ylabel("NDCG")
    ax_ndcg.grid(True, alpha=0.3)

    ax_hit.set_title("Test Hit@20")
    ax_hit.set_ylabel("Hit")
    ax_hit.grid(True, alpha=0.3)

    for ax in [ax_recall, ax_ndcg, ax_hit]:
        ax.set_xlabel("Test point")

    plt.tight_layout()
    out_path = out_dir / f"{stage_name.lower().replace(' ', '_')}_metrics.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Saved plot: {out_path.name}")


def plot_comparative_summary(all_bests, eval_metrics, out_dir):
    """Bar chart comparing best metrics across stages."""
    fig, (ax_recall, ax_ndcg) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Cross-Stage Best Metrics Comparison", fontsize=14, fontweight="bold")

    stages = []
    recalls = []
    ndcgs = []

    for stage, bests in all_bests.items():
        for key, vals in bests.items():
            label = f"{stage}\n{key}"
            stages.append(label)
            recalls.append(vals["recall"] * 100)  # to percentage
            ndcgs.append(vals["ndcg"] * 100)

    # Also add eval_metrics if available
    if eval_metrics:
        for k, v in eval_metrics.items():
            if "recall" in k:
                stages.append(f"eval.py\n{k}")
                recalls.append(v * 100)
                ndcgs.append(0)  # placeholder
            elif "ndcg" in k:
                stages.append(f"eval.py\n{k}")
                recalls.append(0)
                ndcgs.append(v * 100)

    x = np.arange(len(stages))
    bars_r = ax_recall.bar(x, recalls, color="steelblue", alpha=0.8)
    ax_recall.set_title("Recall@20 (%)")
    ax_recall.set_xticks(x)
    ax_recall.set_xticklabels(stages, rotation=45, ha="right", fontsize=7)
    for bar, val in zip(bars_r, recalls):
        if val > 0:
            ax_recall.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                           f"{val:.1f}", ha="center", fontsize=7)

    bars_n = ax_ndcg.bar(x, ndcgs, color="coral", alpha=0.8)
    ax_ndcg.set_title("NDCG@20 (%)")
    ax_ndcg.set_xticks(x)
    ax_ndcg.set_xticklabels(stages, rotation=45, ha="right", fontsize=7)
    for bar, val in zip(bars_n, ndcgs):
        if val > 0:
            ax_ndcg.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                         f"{val:.1f}", ha="center", fontsize=7)

    plt.tight_layout()
    out_path = out_dir / "comparative_summary.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Saved plot: {out_path.name}")


def plot_pruning_progression(log_path, out_dir):
    """Plot recall vs pruning sparsity over PRN runs from student log."""
    if not log_path.exists():
        return
    lines = log_path.read_text(errors="replace").splitlines()
    prn_data = []
    seen = set()
    for line in lines:
        # Match: PRN:[N] ... Recall:[...] ... Adj:[spar]% Emb:[spar]%
        m = re.search(
            r"PRN:\[(\d+)\].*?Recall:\[([\d.]+)\].*?NDCG:\[([\d.]+)\].*?"
            r"Adj:\[([\d.]+)%\].*?Emb:\[([\d.]+)%\]",
            line,
        )
        if m:
            prn = int(m.group(1))
            recall = float(m.group(2))
            ndcg = float(m.group(3))
            adj_spar = float(m.group(4))
            emb_spar = float(m.group(5))
            key = (prn, adj_spar, emb_spar)
            if key not in seen:
                seen.add(key)
                prn_data.append((prn, adj_spar, emb_spar, recall, ndcg))

    if not prn_data:
        return

    prn_data.sort(key=lambda x: (x[0], x[1]))

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twiny()
    fig.suptitle("Student Model: Recall vs Pruning Progression", fontsize=14, fontweight="bold")

    labels = []
    recalls = []
    ndcgs = []
    for prn, adj, emb, rec, ndcg in prn_data:
        labels.append(f"PRN{prn}\nA{adj:.0f}E{emb:.0f}")
        recalls.append(rec * 100)
        ndcgs.append(ndcg * 100)

    x = np.arange(len(labels))
    width = 0.35
    ax1.bar(x - width / 2, recalls, width, label="Recall@20 (%)", color="steelblue", alpha=0.8)
    ax1.bar(x + width / 2, ndcgs, width, label="NDCG@20 (%)", color="coral", alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.set_ylabel("Metric (%)")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    # Annotate with exact values
    for i, (rec, ndcg) in enumerate(zip(recalls, ndcgs)):
        ax1.text(i - width / 2, rec + 0.5, f"{rec:.1f}", ha="center", fontsize=6)
        ax1.text(i + width / 2, ndcg + 0.3, f"{ndcg:.1f}", ha="center", fontsize=6)

    plt.tight_layout()
    out_path = out_dir / "pruning_progression.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Saved plot: {out_path.name}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_results.py <run_directory>")
        sys.exit(1)

    run_dir = Path(sys.argv[1]).resolve()
    if not run_dir.is_dir():
        print(f"ERROR: Not a directory: {run_dir}")
        sys.exit(1)

    run_name = run_dir.name
    out_dir = run_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    print(f"Analyzing run: {run_name}")
    print(f"Output dir:   {out_dir}")
    print()

    # Gather .his files per stage
    stages = {}
    for stage in ["teacher", "intermediate", "student"]:
        stage_dir = run_dir / stage
        his_files = {}
        if stage_dir.is_dir():
            for f in sorted(stage_dir.glob("*.his")):
                label = f.stem
                # Shorten long prefixes
                for prefix in ["fnl_student_his_", "mid_tea_his_", "tea_his_"]:
                    if label.startswith(prefix):
                        label = label[len(prefix):]
                        break
                his_files[label] = f
        if his_files:
            stages[stage] = his_files

    # Load eval_metrics.json
    eval_json = run_dir / "student" / "eval_metrics.json"
    eval_metrics = {}
    if eval_json.exists():
        import json
        eval_metrics = json.loads(eval_json.read_text())

    # Print summary table
    print("=" * 90)
    print(f"{'Stage':<15} {'Best Type':<32} {'Recall@20':>10} {'NDCG@20':>10} {'PRN':>5} {'Adj%':>8} {'Emb%':>8}")
    print("=" * 90)

    all_bests = {}
    for stage_name, his_files in stages.items():
        log_path = run_dir / stage_name / f"{stage_name}.log"
        bests = parse_best_from_log(log_path)
        all_bests[stage_name] = bests
        if bests:
            for key, vals in bests.items():
                print(f"{stage_name:<15} {key:<32} {vals['recall']*100:>9.2f}% {vals['ndcg']*100:>9.2f}% {vals['prn']:>5} {vals['adj_spar']:>7.1f}% {vals['emb_spar']:>7.1f}%")
        else:
            print(f"{stage_name:<15} {'(no best summary found)':<32}")

    # Print eval metrics
    if eval_metrics:
        print("-" * 90)
        print(f"{'eval.py':<15} {'standalone evaluation':<32}", end="")
        for k in sorted(eval_metrics):
            val = eval_metrics[k]
            print(f"  {k}: {val:.4f} ({val*100:.2f}%)", end="")
        print()

    print("=" * 90)
    print()

    # Generate plots
    print("Generating plots...")

    for stage_name, his_files in stages.items():
        plot_stage_metrics(his_files, stage_name.capitalize(), out_dir)

    # Comparative bar chart
    if any(all_bests.values()):
        plot_comparative_summary(all_bests, eval_metrics, out_dir)

    # Eval discrepancy analysis
    if eval_metrics and "student" in all_bests:
        best_student = max(all_bests["student"].values(), key=lambda v: v["recall"])
        train_recall = best_student["recall"] * 100
        eval_recall = eval_metrics.get("recall@20", 0) * 100
        if train_recall > 0 and eval_recall > 0:
            ratio = train_recall / max(eval_recall, 0.001)
            print()
            print(f"NOTE: Training best recall@20 = {train_recall:.2f}%, eval.py recall@20 = {eval_recall:.2f}% ({ratio:.0f}x gap)")
            print(f"  This suggests evaluate.py is not correctly loading model weights.")
            print(f"  Investigate: load_state_dict key mapping, adj_stu consistency, or data path differences.")

    # Pruning progression from student log
    student_log = run_dir / "student" / "student.log"
    plot_pruning_progression(student_log, out_dir)

    print()
    print(f"All plots saved to: {out_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
