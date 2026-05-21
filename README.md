# LightReviewGNN

LightReviewGNN distills a deep teacher LightGCN into a compact, pruned student model for recommendation, using **semantic review-edge features** to guide message passing, knowledge distillation, and pruning. On `amazon2013_Tools_Home_Improvement` (2,473 users, 1,758 items, 20k interactions), the hierarchical distillation pipeline improves Recall@20 from 0.4128 (teacher) → 0.4292 (intermediate) → 0.4314 (unpruned student), and the pruned student retains 0.3911 after removing 52% of edges and 68% of embedding dimensions.

A dataset is included at `datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges/` so the project runs out of the box.

## Table of Contents

- [Quick Start (Local)](#quick-start-local)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Local Deployment](#local-deployment)
- [Remote Deployment](#remote-deployment)
- [Evaluating Existing Checkpoints](#evaluating-existing-checkpoints)
- [Analyzing Results](#analyzing-results)
- [Output Files](#output-files)
- [Command Reference](#command-reference)
- [Troubleshooting](#troubleshooting)

---

## Quick Start (Local)

The included dataset lets you train and evaluate immediately locally.

**Prerequisite:**  `scipy`, `torch-sparse`, and `torch-scatter`. Install once:

```bash
pip install scipy torch-sparse torch-scatter matplotlib

# Or directly install correct versions if that doesn't work:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html

```

**Smoke test (2 epochs, ~60 sec):**

```bash
python pretrainTeacher.py \
    --data_dir datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges \
    --gpu 0 --epoch_tea 2 --tstEpoch 1 --batch 32768 --tstBat 128 \
    --latdim 32 --gnn_layer 2 --adj_aug False
```

**Full 3-stage pipeline (all commands run from `LightReviewGnn/`):**

```bash
# Stage 1: Teacher (400 epochs)
python pretrainTeacher.py \
    --data_dir datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges \
    --gpu 0 --epoch_tea 400 --tstEpoch 5 --batch 8192 --tstBat 128 \
    --latdim 64 --gnn_layer 6 --lr 0.0004 --reg 1e-9 --seed 12 \
    --adj_aug False \
    --model_save_path outModels/teacher/tea_ckpts \
    --his_save_path outModels/teacher/tea_his

# Stage 2: Intermediate KD (180 epochs)
python Main.py \
    --data_dir datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges \
    --gpu 0 --tstEpoch 5 --batch 8192 --tstBat 128 --seed 12 \
    --latdim 64 --gnn_layer 4 --lr 0.001 --reg 1e-5 --ereg 1e-8 \
    --adj_aug True --adj_aug_layer 1 --adj_aug_sample True --adj_aug_sample_ratio 0.9 \
    --mask_epoch 180 --fix_epoch 1 \
    --train_middle_model True --distill_from_middle_model False --distill_from_teacher_model True \
    --teacher_model outModels/teacher/tea_ckpts.mod \
    --model_save_path outModels/intermediate/mid_tea_ckpts \
    --his_save_path outModels/intermediate/mid_tea_his \
    --PRUNING_START 1 --PRUNING_END 1

# Stage 3: Student + Pruning (180+80 epochs)
python Main.py \
    --data_dir datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges \
    --gpu 0 --tstEpoch 5 --batch 8192 --tstBat 128 --seed 12 \
    --latdim 64 --gnn_layer 2 --lr 0.001 --reg 1e-6 --ereg 1e-8 \
    --adj_aug True --adj_aug_layer 1 --adj_aug_sample True --adj_aug_sample_ratio 0.9 \
    --mask_epoch 180 --fix_epoch 80 \
    --train_middle_model False --distill_from_middle_model True --distill_from_teacher_model False \
    --middle_teacher_model outModels/intermediate/mid_tea_ckpts_best_global_100_100.mod \
    --model_save_path outModels/student/fnl_student_ckpts \
    --his_save_path outModels/student/fnl_student_his \
    --PRUNING_START 1 --PRUNING_END 8 \
    --pruning_percent_adj 0.10 --pruning_percent_emb 0.15 \
    --use_adj_mask_aug True --use_SM_edgeW2aug True \
    --adj_mask_aug1 0.05 --adj_mask_aug2 0.0001

# Evaluate
python evaluate.py \
    --data_dir datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges \
    --checkpoint "outModels/student/fnl_student_ckpts_best_global_*.mod" \
    --model_type student --gpu 0 --latdim 64 --gnn_layer 2 \
    --topk 10 20 --batch 8192 --tst_bat 128 --seed 12 \
    --output_json outModels/student/eval_metrics.json

# Analyze
python analyze_results.py outModels
```

**CPU-only:** Remove `--gpu 0`, reduce `--epoch_tea` to 100, use `--adj_aug False`.

---

## How It Works

### Architecture

The model builds a bipartite user-item graph from purchase interactions, then propagates embeddings through GCN layers. At each layer, two types of messages are combined:

```
new_embeds = (purchase_adjacency @ prev_embeds)        # Standard GCN message
           + review_messages(prev_embeds)               # Semantic review-edge message
new_embeds = stabilize(new_embeds)                      # Clamp to prevent explosion
```

**Review-edge messages** are the key innovation. Each user-item interaction has an associated semantic feature vector (e.g., a MiniLM text embedding of the review). At each GCN layer, for every review edge (u, i) with feature f:

1. Project the feature: `r = tanh(Linear(f))` → L2-normalize
2. Message item→user: `user_out = embedding[i] + alpha * r`  (alpha=0.1)
3. Message user→item: `item_out = embedding[u] + alpha * r`
4. These are weighted by `D^{-1/2}` and scatter-added to the output

Items with similar review semantics produce similar messages, pushing related items closer in embedding space.

### 3-Stage Training Pipeline

```
Stage 1: Teacher Pretraining     400 epochs, 6 GCN layers
          ↓
Stage 2: Intermediate KD          180 epochs, 4 GCN layers
          ↓
Stage 3: Student + Pruning        180+80 epochs, 2 GCN layers, 8 pruning runs
          ↓
Final standalone evaluation
```

#### Stage 1 — Teacher (pretrainTeacher.py)

A deep LightGCN is trained with BPR loss on purchase interactions. The teacher uses the full adjacency (`adj_tea`) with review-edge messages. No pruning or distillation. The checkpoint is saved as `tea_ckpts.mod`.

#### Stage 2 — Intermediate Knowledge Distillation (Main.py)

A smaller LightGCN (4 layers) is trained to mimic the teacher through a multi-component loss:

| Loss Component | Purpose |
|---|---|
| BPR loss | Standard pairwise ranking |
| InfoNCE KD | Match hidden-layer embeddings to teacher |
| KL divergence KD | Match output rankings to teacher |
| Uniformity (log-sum-exp) | Prevent embedding collapse |
| L2 regularization | Weight decay |

The intermediate model serves as a smoother distillation target for the student.

#### Stage 3 — Student + Iterative Magnitude Pruning (Main.py)

A 2-layer LightGCN is trained with distillation from the intermediate model. **8 pruning runs** alternate between training and pruning:

```
For each pruning run (0 through 7):
    Mask phase (180 epochs): Train edge weights + embeddings
    Fix phase (80 epochs):   Freeze edges, train embeddings only
    Prune: Remove lowest-magnitude edges (10% per run) and embedding dims (15% per run)
    Rewind: Restore to snapshot weights, keep the mask structure
```

After 8 pruning runs:
- **Edge sparsity**: ~48% of original edges retained (52% pruned)
- **Embedding sparsity**: ~32% of embedding dimensions retained (68% pruned)
- **Recall@20**: ~0.39 (within 0.02 of the unpruned student)

The pruning uses **subspace contrastive uniformity** as a regularizer — a contrastive loss that encourages pruned masks to maintain uniform coverage of the embedding space, preventing the model from collapsing into a narrow subspace.

### Distillation Flow

```
Teacher (6-layer) ──KD──▶ Intermediate (4-layer) ──KD──▶ Student (2-layer, pruned)
```

Both KD steps use embedding-level (InfoNCE) and prediction-level (KL divergence) losses.

---

## Project Structure

```
LightReviewGnn/
├── pretrainTeacher.py       Stage 1: Teacher pretraining
├── Main.py                  Stage 2 & 3: Intermediate + Student
├── Model.py                 GNN models (LightGCN, LightGCN_sp, review edges)
├── DataHandler.py           Data loading, graph construction
├── Params.py                Command-line argument definitions
├── pruning_gcn.py           Iterative magnitude pruning logic
├── evaluate.py              Standalone evaluation on trained checkpoints
├── analyze_results.py       Result visualization (plots + summary tables)
├── train_pipeline.py        Local 3-stage orchestrator
├── Utils/                   Utility functions (InfoNCE, BPR, regularization)
├── datasets/                Included NPZ dataset (Amazon 2013 Tools)
├── scripts/
│   └── lightreviewgnn_train.ps1   Remote deployment (SSH + tmux)
├── Datasets/                Legacy pickle-format datasets
└── outModels/               (created) Output models, logs, and analysis
```

---

## Local Deployment

### Setup

Use the Python environment from the sibling `LightGNN` project, or create a new one:

```bash
# Option A: Use LightGNN dev environment (if sibling project exists)
../LightGNN/env/Scripts/python.exe --version   # should be Python 3.12+
../LightGNN/env/Scripts/pip.exe install scipy torch-sparse torch-scatter matplotlib

# Option B: Create a fresh environment
python -m venv env
env/Scripts/pip.exe install torch --index-url https://download.pytorch.org/whl/cu124
env/Scripts/pip.exe install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
env/Scripts/pip.exe install scipy numpy matplotlib
```

### Included Dataset

The dataset `amazon2013_Tools_Home_Improvement_minilm_l12_edges` is bundled at `datasets/`:

| Field | Description |
|---|---|
| `num_users` / `num_items` | 2,473 users, 1,758 items |
| `train_user_ids` / `train_item_ids` | 20,335 training interactions |
| `test_user_ids` / `test_item_ids` | 3,540 test interactions |
| `review_edge_features` | 384-dim MiniLM-L12 embeddings of review text |

To use a different NPZ dataset, place it in `datasets/` and pass `--data_dir datasets/<name>`.

### Training

Run each stage sequentially from `LightReviewGnn/`. See [Quick Start](#quick-start-local) for copy-paste commands. Results go to `outModels/<stage>/`.

### Evaluation

```bash
../LightGNN/env/Scripts/python.exe evaluate.py \
    --data_dir datasets/amazon2013_Tools_Home_Improvement_minilm_l12_edges \
    --checkpoint outModels/student/fnl_student_ckpts_best_global_*.mod \
    --model_type student --gpu 0 --latdim 64 --gnn_layer 2 \
    --topk 10 20 --batch 8192 --tst_bat 128 --seed 12 \
    --output_json eval_out.json
```

Add `--verbose` to see mask statistics, embedding norms, and prediction diagnostics.

Use `--model_type` teacher / intermediate to evaluate those stages.

### Analysis

```bash
../LightGNN/env/Scripts/python.exe analyze_results.py outModels
```

Generates plots and a summary table in `outModels/analysis/`.

---

## Remote Deployment

The PowerShell script `scripts/lightreviewgnn_train.ps1` deploys and runs the pipeline on a remote Linux server via SSH + tmux.

### Prerequisites

- Python 3.12+ with PyTorch (CUDA) on the remote
- `scipy`, `torch-sparse`, `torch-scatter` installed
- `tmux` for detached execution

### Usage

```powershell
.\scripts\lightreviewgnn_train.ps1 `
    -HostName "root@<server_ip>" -Port 47892 `
    -DatasetName "ama13_tools" -Seed 12 -GPU 0
```

### Key Flags

| Flag | Purpose |
|---|---|
| `-DatasetName` | Dataset alias: `ama13_tools`, `ama18_movies`, `ama13_toys` |
| `-QuickSmoke` | Minimal run (2 epochs, 1 pruning run, 32-dim) to verify setup |
| `-SkipTeacher / -SkipIntermediate / -SkipStudent` | Skip stages |
| `-TeacherCheckpoint / -IntermediateCheckpoint` | Use existing checkpoint |
| `-DownloadOnly` | Download results without training |
| `-OnlyEval` | Skip training, run evaluation only on existing checkpoints |
| `-SkipUploadCode` | Skip uploading code (if already deployed) |
| `-SkipUploadData` | Skip uploading dataset (if already on remote) |
| `-InstallDeps` | Install Python packages on remote |
| `-NoReviewEdges` | Disable review-edge features |

### Monitoring

```bash
ssh -p port root@<server_ip> "tail -f /workspace/lightreviewgnn/runs/<RunName>/pipeline.log"
ssh -p port root@<server_ip> "tmux attach -t <RunName>"
```

### Dataset Aliases

| Alias | Remote Path |
|---|---|
| `ama13_tools` | `amazon2013_Tools_Home_Improvement_minilm_l12_edges` |
| `ama18_movies` | `amazon2018_movies_minilm_l12_edges` |
| `ama13_toys` | `amazon2013_Toys_Games_minilm_l12_edges` |

---

## Output Files

### Run Directory Structure

```
runs/<RunName>/  (remote)  or  outModels/  (local)
├── teacher/
│   ├── teacher.log       Training log
│   ├── tea_ckpts.mod     Model checkpoint
│   ├── tea_his.his       Metrics history (pickle)
│   └── eval_metrics.json (if evaluated)
├── intermediate/
│   ├── intermediate.log
│   ├── mid_tea_ckpts_best_global_100_100.mod
│   ├── mid_tea_ckpts_best_w_edge_wei_100_100.mod
│   ├── mid_tea_ckpts_2nd_best_w_edge_wei_100_100.mod
│   └── mid_tea_his_*.his
└── student/
    ├── student.log
    ├── evaluate.log
    ├── eval_metrics.json
    ├── fnl_student_ckpts_best_global_*.mod
    ├── fnl_student_ckpts_best_w_edge_wei_*.mod
    ├── fnl_student_ckpts_2nd_best_w_edge_wei_*.mod
    └── fnl_student_his_*.his
```

### Checkpoint Naming

| Postfix | Meaning |
|---|---|
| `_best_global_X_Y` | Best overall result; X=adjacency%, Y=embedding% retained |
| `_best_w_edge_wei_X_Y` | Best during train-mask phase |
| `_2nd_best_w_edge_wei_X_Y` | Runner-up during train-mask phase |

### `.his` Files

Pickled dict with per-epoch metrics: `TrainLoss`, `TestLoss`, `TrainRecall`, `TestRecall`, `TrainNDCG`, `TestNDCG`, `TrainHit`, `TestHit`.

### `.mod` Files

PyTorch checkpoints. Load with `torch.load(path, weights_only=False)['model']`. The saved object is a `Model` wrapper containing `.teacher`, `.student`, `.middle_teacher` sub-models.

---

## Command Reference

### `pretrainTeacher.py`

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | (required) | NPZ dataset directory |
| `--epoch_tea` | 600 | Training epochs |
| `--lr` | 0.0004 | Learning rate |
| `--reg` | 1e-9 | L2 regularization |
| `--latdim` | 64 | Embedding dimension |
| `--gnn_layer` | 6 | GCN layers |
| `--gpu` | 0 | GPU device |
| `--batch` | 4096 | Batch size |
| `--tstBat` | 64 | Test batch size |
| `--topk` | 20 | Top-K for metrics |
| `--tstEpoch` | 1 | Test every N epochs |
| `--adj_aug` | True | Build augmented adjacency (set False for large datasets) |

### `Main.py` (Intermediate + Student)

| Argument | Default | Description |
|---|---|---|
| `--train_middle_model` | False | True = intermediate, False = student |
| `--distill_from_middle_model` | True | Use intermediate as KD target |
| `--teacher_model` | (path) | Teacher checkpoint |
| `--middle_teacher_model` | (path) | Intermediate checkpoint |
| `--mask_epoch` | 180 | Epochs for mask phase |
| `--fix_epoch` | 80 | Epochs for fix-mask phase |
| `--adj_aug` | True | Build augmented adjacency |
| `--adj_aug_sample` | True | Sample edges by weight |
| `--adj_aug_sample_ratio` | 0.9 | Sampling retention ratio |
| `--PRUNING_START` | 1 | First pruning run |
| `--PRUNING_END` | 13 | Last pruning run |
| `--pruning_percent_adj` | 0.10 | Edges pruned per run |
| `--pruning_percent_emb` | 0.15 | Embedding dims pruned per run |
| `--use_review_edges` | True | Enable review-edge features |
| `--review_alpha` | 0.1 | Review message scaling |

### `evaluate.py`

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | (required) | .mod file (supports `*.mod` glob) |
| `--model_type` | student | teacher / student / intermediate |
| `--verbose` | False | Print mask stats, embedding norms, prediction diagnostics |

---

## Troubleshooting

### CUDA Out of Memory during data loading

**Symptom:** OOM in `DataHandler.makeTorchAdj` during sparse matmul.

**Fix:** Pass `--adj_aug False` for teacher and student (they don't need `adj_closure`). For intermediate, ensure `--adj_aug_sample True`.

### CUDA Out of Memory during forward pass

**Symptom:** OOM in `_review_messages` or `forward`.

**Fix:** Ensure `Model.py` has the chunked `_review_messages` (200k edges at a time) and `pretrainTeacher.py` has `with t.no_grad():` in testEpoch. For large datasets, reduce `--gnn_layer` or `--latdim`.

### evaluate.py gives low recall (mismatch vs training log)

**Symptom:** Training reports 0.43 recall but evaluate.py reports 0.14.

**Causes:**
1. Checkpoint from a partially-trained run (verify full epoch count was used)
2. Wrong `--model_type` (must match checkpoint: teacher/student/intermediate)
3. Checkpoint loaded is `best_global_100_100` (from early PRN) instead of the actual best (which may be at a later PRN with lower sparsity in the filename). Try evaluating all `best_global_*.mod` files to find the best one.

### Training slow on large datasets

**Symptom:** ~2 steps/second on datasets with >2M interactions.

**Mitigations:**
- Review features are projected once per forward pass and reused across GCN layers
- Review messages processed in 200k-edge chunks for memory efficiency
- Use `--adj_aug False` for teacher to skip unnecessary augmentation
- Reduce `--gnn_layer` or `--batch` for faster iterations
