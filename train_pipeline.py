"""
LightGNN training pipeline orchestrator.

Runs the 3-stage LightGNN pipeline:
  1. Teacher pretraining  (pretrainTeacher.py)
  2. Intermediate KD model (Main.py --train_middle_model=True)
  3. Student pruning        (Main.py --distill_from_middle_model=True)

Usage:
  python train_pipeline.py --data_dir ../Codex/runs/amazon2018_movies_minilm_l12_edges --run_name ama18_test --gpu 0

The stages run sequentially; each depends on the previous stage's checkpoint.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_stage(name: str, cmd: list[str], log_file: Path) -> int:
    print(f"\n{'=' * 70}")
    print(f"  STAGE: {name}")
    print(f"  START: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=Path(__file__).resolve().parent,
        )
        for line in proc.stdout:
            print(line, end="")
            lf.write(line)
        proc.wait()
    print(f"  FINISH: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  RETURN: {proc.returncode}")
    print(f"{'=' * 70}")
    return proc.returncode


def build_base_args(args: argparse.Namespace) -> list[str]:
    return [
        "--data_dir", args.data_dir,
        "--gpu", args.gpu,
        "--tstEpoch", str(args.tst_epoch),
        "--batch", str(args.batch_size),
        "--tstBat", str(args.tst_bat),
        "--topk", str(args.topk),
        "--seed", str(args.seed),
    ]


def train_teacher(args: argparse.Namespace, output_dir: Path) -> int:
    model_path = str(output_dir / "tea_ckpts")
    his_path = str(output_dir / "tea_his")
    cmd = [
        sys.executable, "-u", "pretrainTeacher.py",
        *build_base_args(args),
        "--epoch_tea", str(args.teacher_epochs),
        "--lr", str(args.lr_teacher),
        "--reg", str(args.reg_teacher),
        "--latdim", str(args.teacher_latdim),
        "--gnn_layer", str(args.teacher_gnn_layer),
        "--model_save_path", model_path,
        "--his_save_path", his_path,
    ]
    return run_stage("Teacher Pretraining", cmd, output_dir / "teacher.log")


def train_intermediate(args: argparse.Namespace, output_dir: Path, teacher_ckpt: Path) -> int:
    model_path = str(output_dir / "mid_tea_ckpts")
    his_path = str(output_dir / "mid_tea_his")
    cmd = [
        sys.executable, "-u", "Main.py",
        *build_base_args(args),
        "--latdim", str(args.student_latdim),
        "--gnn_layer", str(args.mid_gnn_layer),
        "--adj_aug", "True",
        "--adj_aug_layer", "1",
        "--adj_aug_sample", "True",
        "--adj_aug_sample_ratio", "0.9",
        "--use_adj_mask_aug", "False",
        "--use_SM_edgeW2aug", "False",
        "--mask_epoch", str(args.mid_epochs),
        "--lr", str(args.lr_mid),
        "--reg", str(args.reg_mid),
        "--distill_from_middle_model", "False",
        "--distill_from_teacher_model", "True",
        "--train_middle_model", "True",
        "--teacher_model", str(teacher_ckpt),
        "--model_save_path", model_path,
        "--his_save_path", his_path,
        "--PRUNING_START", "1",
        "--PRUNING_END", "1",
    ]
    return run_stage("Intermediate KD Model", cmd, output_dir / "intermediate.log")


def train_student(args: argparse.Namespace, output_dir: Path, mid_ckpt: Path) -> int:
    model_path = str(output_dir / "fnl_student_ckpts")
    his_path = str(output_dir / "fnl_student_his")
    cmd = [
        sys.executable, "-u", "Main.py",
        *build_base_args(args),
        "--latdim", str(args.student_latdim),
        "--gnn_layer", str(args.student_gnn_layer),
        "--adj_aug", "True",
        "--adj_aug_layer", "1",
        "--adj_aug_sample", "True",
        "--adj_aug_sample_ratio", "0.9",
        "--use_adj_mask_aug", "True",
        "--use_SM_edgeW2aug", "True",
        "--adj_mask_aug1", "0.05",
        "--adj_mask_aug2", str(args.adj_mask_aug2),
        "--use_mTea2drop_edges", "True",
        "--use_tea2drop_edges", "False",
        "--mask_epoch", str(args.student_mask_epochs),
        "--fix_epoch", str(args.student_fix_epochs),
        "--lr", str(args.lr_student),
        "--reg", str(args.reg_student),
        "--distill_from_middle_model", "True",
        "--distill_from_teacher_model", "False",
        "--train_middle_model", "False",
        "--middle_teacher_model", str(mid_ckpt),
        "--model_save_path", model_path,
        "--his_save_path", his_path,
        "--PRUNING_START", str(args.pruning_start),
        "--PRUNING_END", str(args.pruning_end),
        "--pruning_percent_adj", str(args.pruning_percent_adj),
        "--pruning_percent_emb", str(args.pruning_percent_emb),
    ]
    return run_stage("Student Pruning", cmd, output_dir / "student.log")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LightGNN 3-stage training pipeline"
    )

    g_data = parser.add_argument_group("Data")
    g_data.add_argument("--data_dir", required=True, help="Path to NPZ dataset directory")
    g_data.add_argument("--run_name", required=True, help="Run name for output directory")
    g_data.add_argument("--output_root", default="./runs", help="Root output directory (default: ./runs)")

    g_hw = parser.add_argument_group("Hardware")
    g_hw.add_argument("--gpu", default="0", help="GPU device index")
    g_hw.add_argument("--seed", type=int, default=1234)

    g_batch = parser.add_argument_group("Batching")
    g_batch.add_argument("--batch_size", type=int, default=4096)
    g_batch.add_argument("--tst_bat", type=int, default=64)
    g_batch.add_argument("--topk", type=int, default=20)
    g_batch.add_argument("--tst_epoch", type=int, default=1, help="Test every N epochs")

    g_tea = parser.add_argument_group("Stage 1 — Teacher")
    g_tea.add_argument("--teacher_epochs", type=int, default=600)
    g_tea.add_argument("--lr_teacher", type=float, default=0.0004)
    g_tea.add_argument("--reg_teacher", type=float, default=1e-9)
    g_tea.add_argument("--teacher_latdim", type=int, default=64)
    g_tea.add_argument("--teacher_gnn_layer", type=int, default=8)
    g_tea.add_argument("--skip_teacher", action="store_true", help="Skip teacher stage (use existing checkpoint)")
    g_tea.add_argument("--teacher_ckpt", type=str, default="", help="Path to existing teacher .mod checkpoint")

    g_mid = parser.add_argument_group("Stage 2 — Intermediate KD")
    g_mid.add_argument("--mid_epochs", type=int, default=300)
    g_mid.add_argument("--lr_mid", type=float, default=0.001)
    g_mid.add_argument("--reg_mid", type=float, default=1e-5)
    g_mid.add_argument("--mid_gnn_layer", type=int, default=6)
    g_mid.add_argument("--skip_intermediate", action="store_true", help="Skip intermediate stage")
    g_mid.add_argument("--mid_ckpt", type=str, default="", help="Path to existing intermediate .mod checkpoint")

    g_stu = parser.add_argument_group("Stage 3 — Student (pruning)")
    g_stu.add_argument("--student_mask_epochs", type=int, default=300)
    g_stu.add_argument("--student_fix_epochs", type=int, default=300)
    g_stu.add_argument("--lr_student", type=float, default=0.001)
    g_stu.add_argument("--reg_student", type=float, default=1e-6)
    g_stu.add_argument("--student_gnn_layer", type=int, default=2)
    g_stu.add_argument("--student_latdim", type=int, default=64)
    g_stu.add_argument("--adj_mask_aug2", type=float, default=0.0001)
    g_stu.add_argument("--pruning_start", type=int, default=1)
    g_stu.add_argument("--pruning_end", type=int, default=13)
    g_stu.add_argument("--pruning_percent_adj", type=float, default=0.15)
    g_stu.add_argument("--pruning_percent_emb", type=float, default=0.2)
    g_stu.add_argument("--skip_student", action="store_true", help="Skip student stage")

    args = parser.parse_args()

    output_root = Path(args.output_root)
    run_dir = output_root / args.run_name
    tea_dir = run_dir / "teacher"
    mid_dir = run_dir / "intermediate"
    stu_dir = run_dir / "student"

    print(f"Pipeline: {args.run_name}")
    print(f"  Data:   {args.data_dir}")
    print(f"  Output: {run_dir}")
    print(f"  GPU:    {args.gpu}")
    print()

    steps_done = 0
    failed = []

    teacher_ckpt_path = None
    if not args.skip_teacher:
        ret = train_teacher(args, tea_dir)
        steps_done += 1
        if ret != 0:
            failed.append("teacher")
            print("ERROR: Teacher stage failed. Aborting pipeline.")
            sys.exit(1)
        teacher_ckpt_path = tea_dir / "tea_ckpts.mod"
    else:
        teacher_ckpt_path = Path(args.teacher_ckpt) if args.teacher_ckpt else tea_dir / "tea_ckpts.mod"
        if not teacher_ckpt_path.exists():
            print(f"ERROR: Teacher checkpoint not found at {teacher_ckpt_path}")
            sys.exit(1)
        print(f"Using existing teacher checkpoint: {teacher_ckpt_path}")

    mid_ckpt_path = None
    if not args.skip_intermediate:
        ret = train_intermediate(args, mid_dir, teacher_ckpt_path)
        steps_done += 1
        if ret != 0:
            failed.append("intermediate")
            print("ERROR: Intermediate stage failed. Aborting pipeline.")
            sys.exit(1)
        mid_ckpt_path = mid_dir / "mid_tea_ckpts.mod"
    else:
        mid_ckpt_path = Path(args.mid_ckpt) if args.mid_ckpt else mid_dir / "mid_tea_ckpts.mod"
        if not mid_ckpt_path.exists():
            print(f"ERROR: Intermediate checkpoint not found at {mid_ckpt_path}")
            sys.exit(1)
        print(f"Using existing intermediate checkpoint: {mid_ckpt_path}")

    if not args.skip_student:
        ret = train_student(args, stu_dir, mid_ckpt_path)
        steps_done += 1
        if ret != 0:
            failed.append("student")

    summary = {
        "run_name": args.run_name,
        "data_dir": args.data_dir,
        "stages_completed": steps_done,
        "failed": failed,
        "outputs": {
            "teacher": str(tea_dir),
            "intermediate": str(mid_dir),
            "student": str(stu_dir),
        },
    }
    summary_path = run_dir / "pipeline_summary.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nPipeline complete. Summary saved to {summary_path}")
    if failed:
        print(f"FAILED stages: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
