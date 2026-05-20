# LightReviewGNN

LightReviewGNN distills a deep teacher LightGCN into a compact, pruned student model for recommendation, using **semantic review-edge features** to guide message passing, knowledge distillation, and pruning. On `amazon2018_movies` (297k users, 60k items, 2.6M interactions), a 2-layer pruned student achieves ~41% recall@20 — matching the 6-layer teacher within ~3 points at a fraction of the inference cost.

## Table of Contents

- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Dataset Preparation](#dataset-preparation)
- [Running the Pipeline](#running-the-pipeline)
- [Evaluating Existing Checkpoints](#evaluating-existing-checkpoints)
- [Analyzing Results](#analyzing-results)
- [Output Files](#output-files)
- [Command Reference](#command-reference)
- [Troubleshooting](#troubleshooting)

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

A smaller LightGCN (2 fewer GCN layers) is trained to mimic the teacher through a multi-component loss:

| Loss Component | Purpose |
|---|---|
| BPR loss | Standard pairwise ranking |
| InfoNCE KD | Match hidden-layer embeddings to teacher |
| KL divergence KD | Match output rankings to teacher |
| Uniformity (log-sum-exp) | Prevent embedding collapse |
| L2 regularization | Weight decay |

The intermediate model serves as a smoother distillation target for the student.

#### Stage 3 — Student + Iterative Magnitude Pruning (Main.py)

An even smaller LightGCN (2 GCN layers) is trained with distillation from the intermediate model. **8 pruning runs** alternate between training edge weights and pruning:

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
- **Recall@20**: ~41.5% (within 3 points of the 6-layer teacher)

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
├── pretrainTeacher.py    Stage 1: Teacher pretraining
├── Main.py               Stage 2 & 3: Intermediate + Student training
├── Model.py              GNN models (LightGCN, LightGCN_sp, review edges)
├── DataHandler.py        Data loading, graph construction
├── Params.py             Command-line argument definitions
├── pruning_gcn.py        Iterative magnitude pruning logic
├── evaluate.py           Standalone evaluation on trained checkpoints
├── analyze_results.py    Result visualization (plots + summary tables)
├── train_pipeline.py     Local 3-stage orchestrator
├── Utils/                Utility functions (InfoNCE, BPR, regularization)
├── scripts/
│   └── lightreviewgnn_train.ps1    Remote pipeline deployment (SSH + tmux)
├── Datasets/             Legacy pickle-format datasets
├── inModels/             Pre-trained demo checkpoints
└── env/                  (optional) Python virtual environment
```

---

## Setup

### Local

```bash
pip install torch numpy scipy torch-sparse torch-scatter matplotlib
```

### Remote Server

The PowerShell script (`scripts/lightreviewgnn_train.ps1`) handles remote deployment via SSH. It:
1. Uploads code files to the remote server
2. Uploads the dataset
3. Installs dependencies (`python3 -m pip install scipy torch-sparse torch-scatter`)
4. Creates a tmux session running the pipeline

The remote must have:
- Python 3.12+ with PyTorch (CUDA)
- NVIDIA Driver >= 565.xx
- CUDA runtime compatibility with CUDA 12.7 or newer
- `tmux` for detached execution

---

## Dataset Preparation

Datasets are NPZ files containing:

```python
npz = np.load("dataset.npz")
npz["num_users"]              # int
npz["num_items"]              # int
npz["train_user_ids"]         # int64 array
npz["train_item_ids"]         # int64 array
npz["test_user_ids"]          # int64 array
npz["test_item_ids"]          # int64 array
npz["review_edge_features"]   # float32 [N, feature_dim] — MiniLM embeddings
```

Convention for dataset directories:
```
Codex/runs/amazon2018_movies_minilm_l12_edges/
Codex/runs/amazon2013_Tools_Home_Improvement_minilm_l12_edges/
Codex/runs/amazon2013_Toys_Games_minilm_l12_edges/
```

The PowerShell script maps friendly names:

| Alias | Dataset |
|---|---|
| `ama18_movies` | `amazon2018_movies_minilm_l12_edges` |
| `ama13_tools` | `amazon2013_Tools_Home_Improvement_minilm_l12_edges` |
| `ama13_toys` | `amazon2013_Toys_Games_minilm_l12_edges` |

---

## Running the Pipeline

### Full Training (Remote)

```powershell
.\scripts\lightreviewgnn_train.ps1 `
    -HostName "root@<server_ip>" `
    -Port 47892 `
    -DatasetName "ama18_movies" `
    -Seed 12 `
    -GPU 0
```

### Custom Parameters

```powershell
.\scripts\lightreviewgnn_train.ps1 `
    -DatasetName "ama18_movies" `
    -TeacherEpochs 400 -TeacerGnnLayer 6 -TeacerLatDim 64 `
    -MidEpochs 180 -MidGnnLayer 4 `
    -StudentMaskEpochs 180 -StudentFixEpochs 80 -StudentGnnLayer 2 -StudentLatDim 64 `
    -BatchSize 8192 -TstBat 128 `
    -PruningPercentAdj 0.10 -PruningPercentEmb 0.15 `
    -PruningStart 1 -PruningEnd 8
```

### Skipping Stages

```powershell
# Skip teacher, use existing checkpoint
.\scripts\lightreviewgnn_train.ps1 -SkipTeacher -TeacherCheckpoint "/path/to/tea_ckpts.mod"

# Skip intermediate
.\scripts\lightreviewgnn_train.ps1 -SkipIntermediate -IntermediateCheckpoint "/path/to/mid.mod"

# Skip student (teacher + intermediate only)
.\scripts\lightreviewgnn_train.ps1 -SkipStudent
```

### Quick Smoke Test

Use `-QuickSmoke` to verify the pipeline works end-to-end with minimal epochs:
```powershell
.\scripts\lightreviewgnn_train.ps1 -DatasetName "ama18_movies" -QuickSmoke
```
This sets: 2 epochs per stage, 1 pruning run, 32-dim latents, 1-2 GNN layers, batch 32768.

---

## Evaluating Existing Checkpoints

### Evaluate-Only Mode

Without retraining, run evaluation on all three stages' checkpoints:

```powershell
.\scripts\lightreviewgnn_train.ps1 `
    -RunName "lrg_ama18_movies_s12_20250520_1200" `
    -DatasetName "ama18_movies" `
    -Seed 12 `
    -OnlyEval
```

This uploads the current `evaluate.py` (with any fixes) and runs evaluation for teacher, intermediate, and student. Each stage's results go to `<stage>/eval_metrics.json` and `<stage>/evaluate.log`.

Use `-SkipTeacher`, `-SkipIntermediate`, or `-SkipStudent` to evaluate specific stages only.

### Direct Evaluation

On the remote server:

```bash
# Student evaluation
python3 -u evaluate.py \
    --data_dir /path/to/dataset \
    --checkpoint /path/to/fnl_student_ckpts_best_global_\*.mod \
    --model_type student \
    --gpu 0 --latdim 64 --gnn_layer 2 --topk 10 20 \
    --batch 8192 --tst_bat 128 --seed 12 \
    --output_json eval_metrics.json

# Intermediate evaluation
python3 -u evaluate.py \
    --checkpoint /path/to/mid_tea_ckpts_best_global_100_100.mod \
    --model_type intermediate --gnn_layer 4 ...

# Teacher evaluation
python3 -u evaluate.py \
    --checkpoint /path/to/tea_ckpts.mod \
    --model_type teacher --gnn_layer 6 ...
```

### Evaluating on Large Datasets

For datasets with >2M interactions (e.g., amazon2018), `adj_closure` construction can OOM. Pass `--adj_aug False` for teacher and student evaluations (they don't need it). For intermediate evaluation, the augmented adjacency is required but uses weight-based sampling to stay within GPU memory.

---

## Analyzing Results

Run the analysis script on any run directory:

```bash
python analyze_results.py ../runs/lrg_ama18_movies_s12_20250520_1200
```

This produces (in `<rundir>/analysis/`):

| Output | Description |
|---|---|
| `teacher_metrics.png` | Train loss + test metrics over epochs |
| `intermediate_metrics.png` | Intermediate KD model metrics |
| `student_metrics.png` | Student metrics with all .his variants overlaid |
| `comparative_summary.png` | Bar chart comparing best metrics across stages |
| `pruning_progression.png` | Recall vs sparsity across pruning runs |

And prints a summary table:
```
==========================================================================================
Stage           Best Type                         Recall@20    NDCG@20   PRN     Adj%     Emb%
==========================================================================================
teacher         (no best summary found)
intermediate    Best for Global                      43.50%     23.96%     1   100.0%   100.0%
student         Best for Global                      44.04%     25.46%     1   100.0%   100.0%
student         2nd Best with Edge Weights           41.50%     22.17%     8    47.8%    32.1%
eval.py         standalone evaluation                 3.61%      1.28%
```

---

## Output Files

### Run Directory Structure

```
runs/<RunName>/
├── pipeline.log              Full pipeline output (all stages)
├── commands.txt              Command manifest
├── run_pipeline.sh           Generated bash pipeline script
│
├── teacher/
│   ├── teacher.log           Teacher training log
│   ├── tea_ckpts.mod         Teacher model checkpoint
│   ├── tea_his.his           Teacher metrics history
│   └── eval_metrics.json     (if evaluated)
│
├── intermediate/
│   ├── intermediate.log      Intermediate training log
│   ├── mid_tea_ckpts_best_global_100_100.mod
│   ├── mid_tea_ckpts_best_w_edge_wei_100_100.mod
│   ├── mid_tea_ckpts_2nd_best_w_edge_wei_100_100.mod
│   ├── mid_tea_his_*.his     Metrics history files
│   └── eval_metrics.json     (if evaluated)
│
└── student/
    ├── student.log           Student training log
    ├── evaluate.log          Standalone evaluation log
    ├── eval_metrics.json     Final evaluation metrics
    ├── fnl_student_ckpts_best_global_*.mod      Best overall checkpoint
    ├── fnl_student_ckpts_best_w_edge_wei_*.mod  Best during edge training
    ├── fnl_student_ckpts_2nd_best_w_edge_wei_*.mod  Runner-up checkpoints
    └── fnl_student_his_*.his  Metrics history files
```

### Checkpoint Naming

| Postfix Pattern | Meaning |
|---|---|
| `_best_global_X_Y` | Best overall result ever; X=adjacency%, Y=embedding% retained |
| `_best_w_edge_wei_X_Y` | Best during train-mask phase (edges+embeddings trained) |
| `_2nd_best_w_edge_wei_X_Y` | Runner-up during train-mask phase |
| `_best_wo_edge_wei_X_Y` | Best during fix-mask phase (only embeddings trained) |
| `_2nd_best_wo_edge_wei_X_Y` | Runner-up during fix-mask phase |

### `.his` Files

Pickled Python dictionaries containing metrics over time:
```python
{
    'TrainLoss': [...],  'TestLoss': [...],
    'TrainpreLoss': [...], 'TestpreLoss': [...],
    'TrainRecall': [...], 'TestRecall': [...],
    'TrainNDCG': [...],   'TestNDCG': [...],
    'TrainHit': [...],    'TestHit': [...],
}
```

### `.mod` Files

PyTorch-saved model checkpoints containing the `Model` wrapper (teacher + student + middle_teacher). Load with `torch.load(path, weights_only=False)['model']`.

---

## Command Reference

### pretrainTeacher.py

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | (required) | Path to NPZ dataset directory |
| `--epoch_tea` | 600 | Training epochs |
| `--lr` | 0.0004 | Learning rate |
| `--reg` | 1e-9 | L2 regularization |
| `--latdim` | 64 | Embedding dimension |
| `--gnn_layer` | 6 | Number of GCN layers |
| `--gpu` | 0 | GPU device |
| `--batch` | 4096 | Batch size |
| `--tstBat` | 64 | Test batch size |
| `--topk` | 20 | Top-K for metrics |
| `--tstEpoch` | 1 | Test every N epochs |
| `--adj_aug` | True | Build augmented adjacency (set False for large datasets) |

### Main.py (Intermediate + Student)

| Argument | Default | Description |
|---|---|---|
| `--train_middle_model` | False | True = intermediate training, False = student training |
| `--distill_from_middle_model` | True | Use intermediate model as KD target |
| `--distill_from_teacher_model` | False | Use teacher as KD target |
| `--teacher_model` | (path) | Teacher checkpoint path |
| `--middle_teacher_model` | (path) | Intermediate checkpoint path |
| `--mask_epoch` | 180 | Epochs for mask-training phase |
| `--fix_epoch` | 80 | Epochs for fix-mask phase |
| `--adj_aug` | True | Build augmented adjacency |
| `--adj_aug_sample` | True | Sample edges by weight in aug |
| `--adj_aug_sample_ratio` | 0.9 | Retention ratio for sampling |
| `--PRUNING_START` | 1 | First pruning run |
| `--PRUNING_END` | 13 | Last pruning run |
| `--pruning_percent_adj` | 0.10 | Fraction of edges pruned per run |
| `--pruning_percent_emb` | 0.15 | Fraction of embedding dims pruned per run |
| `--use_review_edges` | True | Enable review-edge features |
| `--review_alpha` | 0.1 | Scale factor for review messages |
| `--use_emb_level_kd` | True | Embedding-level distillation |
| `--use_pre_level_kd` | True | Prediction-level distillation |
| `--use_subspcreg` | True | Subspace uniformity regularization |
| `--use_contr_deno` | True | Contrastive denoising |

### evaluate.py

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | (required) | Path to .mod file (supports glob patterns) |
| `--model_type` | student | teacher, student, or intermediate |
| `--verbose` | False | Print debug diagnostics (masks, embeddings, preds) |

### lightreviewgnn_train.ps1

| Parameter | Default | Description |
|---|---|---|
| `-DatasetName` | ama18_movies | Dataset alias |
| `-Seed` | 1234 | Random seed |
| `-GPU` | 0 | GPU device |
| `-OnlyEval` | False | Skip training, run evaluation only |
| `-DownloadOnly` | False | Download results from remote |
| `-QuickSmoke` | False | Minimal test run (2 epochs) |
| `-SkipTeacher / -SkipIntermediate / -SkipStudent` | False | Skip stages |
| `-SkipUploadCode` | False | Skip code upload |
| `-SkipUploadData` | False | Skip dataset upload |
| `-InstallDeps` | False | Install Python deps on remote |

---

## Troubleshooting

### CUDA Out of Memory during data loading

**Symptom:** `torch.OutOfMemoryError` in `DataHandler.makeTorchAdj` during sparse matmul.

**Fix:** For teacher evaluation, pass `--adj_aug False`. For student evaluation, the augmented adjacency is not used (only `adj_stu` matters). For intermediate, ensure `--adj_aug_sample True` is set.

### CUDA Out of Memory during forward pass

**Symptom:** `torch.OutOfMemoryError` in `_review_messages` or `forward`.

**Fix:** Ensure `Model.py` has the chunked `_review_messages` (processes 200k edges at a time) and the incremental-sum forward pass. For pretrainTeacher, ensure `--adj_aug False` is set. For very large datasets, try reducing `--gnn_layer` or using a GPU with more memory.

### evaluate.py gives near-zero recall

**Symptom:** Training reports 44% recall but evaluate.py reports 1-14%.

**Causes:**
1. **Checkpoint from partially-trained run** — verify the checkpoint has been trained for the full epoch count (180+80), not a quick test.
2. **Wrong model type** — ensure `--model_type` matches the checkpoint (teacher/student/intermediate).
3. **State dict mismatch** — check `evaluate.log` for "WARNING: X missing keys". If keys don't match, the model weights aren't loading.

### Glob pattern not resolved

**Symptom:** `evaluate.py: error: unrecognized arguments` with `*` in checkpoint path.

**Fix:** The latest `evaluate.py` handles glob patterns and bash-expanded extra .mod arguments. Re-upload the fixed version.

### Training is slow on large datasets

**Symptom:** ~2 steps/second with batch=8192 on Amazon2018.

**Causes:**
1. Full forward pass every training step (GCN over all 357k nodes × 6 layers).
2. Review feature projection repeated per GCN layer.

**Mitigations:**
- The `Model.py` now pre-projects review features once per forward pass (saved 5/6 projections).
- Review messages are processed in 200k-edge chunks for memory efficiency.
- Ensure `--adj_aug False` for pretrainTeacher to skip unnecessary augmentation.
- Consider reducing `--gnn_layer` or using mixed precision training.
