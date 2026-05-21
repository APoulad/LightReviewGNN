param(
    [string]$HostName = "root@77.48.24.250",
    [int]$Port = 47892,

    # Friendly aliases:
    #   ama18_movies -> Codex/runs/amazon2018_movies_minilm_l12_edges
    #   ama13_tools  -> Codex/runs/amazon2013_Tools_Home_Improvement_minilm_l12_edges
    #   ama13_toys   -> Codex/runs/amazon2013_Toys_Games_minilm_l12_edges
    [ValidateSet("ama18_movies", "ama13_tools", "ama13_toys")]
    [string]$DatasetName = "ama18_movies",
    [string]$LocalDatasetDir = "",
    [string]$RemoteDir = "/workspace/lightreviewgnn",
    [string]$RunName = "",
    [string]$GPU = "0",

    [int]$TeacherEpochs = 400,
    [int]$MidEpochs = 180,
    [int]$StudentMaskEpochs = 180,
    [int]$StudentFixEpochs = 80,
    [int]$TeacherLatDim = 64,
    [int]$TeacherGnnLayer = 6,
    [int]$MidGnnLayer = 4,
    [int]$StudentGnnLayer = 2,
    [int]$StudentLatDim = 64,

    [double]$LrTeacher = 0.0004,
    [double]$LrMid = 0.001,
    [double]$LrStudent = 0.001,
    [double]$RegTeacher = 1e-9,
    [double]$RegMid = 1e-5,
    [double]$RegStudent = 1e-6,
    [double]$EReg = 1e-8,

    [int]$BatchSize = 8192,
    [int]$TstBat = 128,
    [int]$Topk = 20,
    [int]$Seed = 1234,
    [int]$TstEpoch = 5,

    [double]$PruningPercentAdj = 0.10,
    [double]$PruningPercentEmb = 0.15,
    [int]$PruningStart = 1,
    [int]$PruningEnd = 8,

    [double]$ReviewAlpha = 0.1,
    [double]$ReviewAlignReg = 0.0001,
    [int]$ReviewAlignSample = 8192,
    [double]$GradClip = 5.0,
    [double]$EmbedClip = 100.0,

    [double]$AdjMaskAug1 = 0.05,
    [double]$AdjMaskAug2 = 0.0001,

    [switch]$SkipUploadData,
    [switch]$SkipUploadCode,
    [switch]$InstallDeps,
    [switch]$SkipTeacher,
    [string]$TeacherCheckpoint = "",
    [switch]$SkipIntermediate,
    [string]$IntermediateCheckpoint = "",
    [switch]$SkipStudent,
    [switch]$NoAdjMaskAug,
    [switch]$NoSMEdgeW2Aug,
    [switch]$NoReviewEdges,
    [switch]$DisableEmbKD,
    [switch]$DisablePredKD,
    [switch]$DisableSubspaceReg,
    [switch]$DisableContrDeno,
    [switch]$QuickSmoke,
    [switch]$DownloadOnly,
    [switch]$TailOnly,
    [switch]$Attach,
    [switch]$OnlyEval
)

$ErrorActionPreference = "Stop"

function Invoke-Remote {
    param([string]$Command)
    ssh -p $Port $HostName $Command
}

function Join-Args {
    param([string[]]$Items)
    return (($Items | Where-Object { $_ -and $_.Trim().Length -gt 0 }) -join " ")
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$datasetMap = @{
    "ama18_movies" = "amazon2018_movies_minilm_l12_edges"
    "ama13_tools"  = "amazon2013_Tools_Home_Improvement_minilm_l12_edges"
    "ama13_toys"   = "amazon2013_Toys_Games_minilm_l12_edges"
}

if ($LocalDatasetDir -eq "") {
    $LocalDatasetDir = Join-Path $repoRoot ("Codex\runs\" + $datasetMap[$DatasetName])
}

if ($RunName -eq "") {
    $stamp = Get-Date -Format "yyyyMMdd_HHmm"
    $RunName = "lrg_${DatasetName}_s${Seed}_${stamp}"
}

if ($QuickSmoke) {
    $TeacherEpochs = 2
    $MidEpochs = 2
    $StudentMaskEpochs = 2
    $StudentFixEpochs = 1
    $TeacherLatDim = 32
    $StudentLatDim = 32
    $TeacherGnnLayer = 2
    $MidGnnLayer = 2
    $StudentGnnLayer = 1
    $BatchSize = 32768
    $TstEpoch = 1
    $PruningEnd = 1
    $DisableSubspaceReg = $true
    $DisableContrDeno = $true
}

if (-not (Test-Path $LocalDatasetDir) -and -not $SkipUploadData -and -not $DownloadOnly -and -not $TailOnly -and -not $Attach -and -not $OnlyEval) {
    throw "Local dataset not found: $LocalDatasetDir"
}

$datasetFolderName = Split-Path -Leaf $LocalDatasetDir
$remoteDataset = "$RemoteDir/datasets/$datasetFolderName"
$remoteOutput = "$RemoteDir/runs/$RunName"
$remoteLog = "$remoteOutput/pipeline.log"
$remoteCommands = "$remoteOutput/commands.txt"

$teacherOutputDir = "$remoteOutput/teacher"
$midOutputDir = "$remoteOutput/intermediate"
$studentOutputDir = "$remoteOutput/student"

$teacherModelPath = "$teacherOutputDir/tea_ckpts"
$midModelPath = "$midOutputDir/mid_tea_ckpts"
$studentModelPath = "$studentOutputDir/fnl_student_ckpts"
$teacherBestCheckpoint = "${teacherModelPath}.mod"
$midBestCheckpoint = "${midModelPath}_best_global_100_100.mod"
$studentBestGlob = "${studentModelPath}_best_global_\*.mod"

if ($DownloadOnly) {
    $localOut = Join-Path $repoRoot "runs\$RunName"
    New-Item -ItemType Directory -Force -Path $localOut | Out-Null
    $remoteTarball = "$remoteOutput/../_lrg_dl_${RunName}.tar"
    Write-Host "Packing remote files (excluding .mod)..."
    Invoke-Remote "cd '$remoteOutput' && tar -cf '$remoteTarball' --exclude='*.mod' ."
    try {
        $localTarball = Join-Path $env:TEMP "_lrg_dl_${RunName}.tar"
        Write-Host "Downloading tarball..."
        scp -P $Port "${HostName}:${remoteTarball}" "$localTarball"
        Write-Host "Extracting..."
        tar -xf "$localTarball" -C "$localOut"
        Remove-Item -Force "$localTarball"
    } finally {
        Invoke-Remote "rm -f '$remoteTarball'"
    }
    Write-Host "Downloaded results (excluding .mod files) to $localOut"
    exit 0
}

if ($TailOnly) {
    Invoke-Remote "tail -f $remoteLog"
    exit 0
}

if ($Attach) {
    Invoke-Remote "tmux attach -t $RunName"
    exit 0
}

Write-Host "=== LightReviewGnn remote pipeline: $RunName ==="
Write-Host "Remote:  ${HostName}:${Port}"
Write-Host "Dataset: $DatasetName -> $datasetFolderName"
Write-Host "Output:  $remoteOutput"
Write-Host ""

Write-Host "Creating remote directories..."
Invoke-Remote "mkdir -p $RemoteDir/runs $RemoteDir/datasets $RemoteDir/logs $teacherOutputDir $midOutputDir $studentOutputDir"

if ($SkipUploadCode) {
    Write-Host "Skipping code upload. Expecting LightReviewGnn files at $RemoteDir"
} else {
    Write-Host "Uploading LightReviewGnn code..."
    scp -P $Port `
        "$projectRoot\DataHandler.py" `
        "$projectRoot\Main.py" `
        "$projectRoot\Model.py" `
        "$projectRoot\Params.py" `
        "$projectRoot\pretrainTeacher.py" `
        "$projectRoot\pruning_gcn.py" `
        "$projectRoot\evaluate.py" `
        "$projectRoot\train_pipeline.py" `
        "${HostName}:${RemoteDir}/"
    scp -P $Port -r "$projectRoot\Utils" "${HostName}:${RemoteDir}/"
}

if ($SkipUploadData) {
    Write-Host "Skipping dataset upload. Expecting remote dataset at $remoteDataset"
} else {
    Write-Host "Uploading dataset: $LocalDatasetDir -> $remoteDataset"
    Invoke-Remote "mkdir -p $remoteDataset"
    scp -P $Port -r "$LocalDatasetDir\*" "${HostName}:${remoteDataset}/"
}

if ($InstallDeps) {
    Write-Host "Installing remote system/Python dependencies without creating a virtual environment..."
    Invoke-Remote "if ! command -v tmux >/dev/null 2>&1; then apt-get update && apt-get install -y tmux; fi"
    Invoke-Remote "cd $RemoteDir && python3 -m pip install --break-system-packages numpy scipy torch-sparse torch-scatter"
    Invoke-Remote "/venv/main/bin/python3 -m pip uninstall -y torch torchvision torchaudio torch-sparse torch-scatter"
    Invoke-Remote "/venv/main/bin/python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 --break-system-packages"
    Invoke-Remote "/venv/main/bin/python3 -m pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.6.0+cu124.html --break-system-packages"
} else {
    Write-Host "Skipping Python dependency install. Use -InstallDeps if the remote is missing scipy/torch_sparse."
    Invoke-Remote "if ! command -v tmux >/dev/null 2>&1; then apt-get update && apt-get install -y tmux; fi"
}

$reviewEdges = if ($NoReviewEdges) { "False" } else { "True" }
$useAdjMaskAug = if ($NoAdjMaskAug) { "False" } else { "True" }
$useSMEdgeW2Aug = if ($NoSMEdgeW2Aug) { "False" } else { "True" }
$useEmbKD = if ($DisableEmbKD) { "False" } else { "True" }
$usePredKD = if ($DisablePredKD) { "False" } else { "True" }
$useSubspaceReg = if ($DisableSubspaceReg) { "False" } else { "True" }
$useContrDeno = if ($DisableContrDeno) { "False" } else { "True" }

$commonArgs = Join-Args @(
    "--data_dir $remoteDataset",
    "--gpu $GPU",
    "--tstEpoch $TstEpoch",
    "--batch $BatchSize",
    "--tstBat $TstBat",
    "--topk $Topk",
    "--seed $Seed",
    "--use_review_edges $reviewEdges",
    "--review_alpha $ReviewAlpha",
    "--review_align_reg $ReviewAlignReg",
    "--review_align_sample $ReviewAlignSample",
    "--grad_clip $GradClip",
    "--embed_clip $EmbedClip",
    "--use_emb_level_kd $useEmbKD",
    "--use_pre_level_kd $usePredKD",
    "--use_subspcreg $useSubspaceReg",
    "--use_contr_deno $useContrDeno",
    "--ereg $EReg"
)

$teacherCmd = Join-Args @(
    "cd $RemoteDir && CUDA_VISIBLE_DEVICES=$GPU /venv/main/bin/python3 -u pretrainTeacher.py",
    $commonArgs,
    "--epoch_tea $TeacherEpochs",
    "--lr $LrTeacher",
    "--reg $RegTeacher",
    "--latdim $TeacherLatDim",
    "--gnn_layer $TeacherGnnLayer",
    "--model_save_path $teacherModelPath",
    "--his_save_path $teacherOutputDir/tea_his",
    "--adj_aug False"
)

$teacherForMid = if ($TeacherCheckpoint -ne "") { $TeacherCheckpoint } else { $teacherBestCheckpoint }
$midCmd = Join-Args @(
    "cd $RemoteDir && CUDA_VISIBLE_DEVICES=$GPU /venv/main/bin/python3 -u Main.py",
    $commonArgs,
    "--latdim $StudentLatDim",
    "--gnn_layer $MidGnnLayer",
    "--adj_aug True",
    "--adj_aug_layer 1",
    "--adj_aug_sample True",
    "--adj_aug_sample_ratio 0.9",
    "--use_adj_mask_aug False",
    "--use_SM_edgeW2aug False",
    "--mask_epoch $MidEpochs",
    "--fix_epoch 1",
    "--lr $LrMid",
    "--reg $RegMid",
    "--distill_from_middle_model False",
    "--distill_from_teacher_model True",
    "--train_middle_model True",
    "--teacher_model $teacherForMid",
    "--model_save_path $midModelPath",
    "--his_save_path $midOutputDir/mid_tea_his",
    "--PRUNING_START 1",
    "--PRUNING_END 1"
)

$middleForStudent = if ($IntermediateCheckpoint -ne "") { $IntermediateCheckpoint } else { $midBestCheckpoint }
$studentCmd = Join-Args @(
    "cd $RemoteDir && CUDA_VISIBLE_DEVICES=$GPU /venv/main/bin/python3 -u Main.py",
    $commonArgs,
    "--latdim $StudentLatDim",
    "--gnn_layer $StudentGnnLayer",
    "--adj_aug True",
    "--adj_aug_layer 1",
    "--adj_aug_sample True",
    "--adj_aug_sample_ratio 0.9",
    "--use_adj_mask_aug $useAdjMaskAug",
    "--use_SM_edgeW2aug $useSMEdgeW2Aug",
    "--adj_mask_aug1 $AdjMaskAug1",
    "--adj_mask_aug2 $AdjMaskAug2",
    "--use_mTea2drop_edges True",
    "--use_tea2drop_edges False",
    "--mask_epoch $StudentMaskEpochs",
    "--fix_epoch $StudentFixEpochs",
    "--lr $LrStudent",
    "--reg $RegStudent",
    "--distill_from_middle_model True",
    "--distill_from_teacher_model False",
    "--train_middle_model False",
    "--middle_teacher_model $middleForStudent",
    "--model_save_path $studentModelPath",
    "--his_save_path $studentOutputDir/fnl_student_his",
    "--PRUNING_START $PruningStart",
    "--PRUNING_END $PruningEnd",
    "--pruning_percent_adj $PruningPercentAdj",
    "--pruning_percent_emb $PruningPercentEmb"
)

$evalStudentCmd = Join-Args @(
    "cd $RemoteDir && CUDA_VISIBLE_DEVICES=$GPU /venv/main/bin/python3 -u evaluate.py",
    "--data_dir $remoteDataset",
    "--checkpoint $studentBestGlob",
    "--model_type student",
    "--gpu $GPU",
    "--latdim $StudentLatDim",
    "--gnn_layer $StudentGnnLayer",
    "--topk 10 20",
    "--batch $BatchSize",
    "--tst_bat $TstBat",
    "--seed $Seed",
    "--output_json $studentOutputDir/eval_metrics.json"
)

$evalTeacherCmd = Join-Args @(
    "cd $RemoteDir && CUDA_VISIBLE_DEVICES=$GPU /venv/main/bin/python3 -u evaluate.py",
    "--data_dir $remoteDataset",
    "--checkpoint $teacherBestCheckpoint",
    "--model_type teacher",
    "--gpu $GPU",
    "--latdim $TeacherLatDim",
    "--gnn_layer $TeacherGnnLayer",
    "--topk 10 20",
    "--batch $BatchSize",
    "--tst_bat $TstBat",
    "--seed $Seed",
    "--output_json $teacherOutputDir/eval_metrics.json"
)

$evalMidCmd = Join-Args @(
    "cd $RemoteDir && CUDA_VISIBLE_DEVICES=$GPU /venv/main/bin/python3 -u evaluate.py",
    "--data_dir $remoteDataset",
    "--checkpoint $midBestCheckpoint",
    "--model_type intermediate",
    "--gpu $GPU",
    "--latdim $StudentLatDim",
    "--gnn_layer $MidGnnLayer",
    "--topk 10 20",
    "--batch $BatchSize",
    "--tst_bat $TstBat",
    "--seed $Seed",
    "--output_json $midOutputDir/eval_metrics.json"
)

if ($OnlyEval) {
    Write-Host "=== LightReviewGnn EVAL-ONLY mode: $RunName ==="
    Write-Host "Remote:  ${HostName}:${Port}"
    Write-Host "Dataset: $DatasetName -> $datasetFolderName"
    Write-Host "Output:  $remoteOutput"
    Write-Host ""

    Write-Host "Creating remote directories..."
    Invoke-Remote "mkdir -p $teacherOutputDir $midOutputDir $studentOutputDir"

    if (-not $SkipUploadCode) {
        Write-Host "Uploading LightReviewGnn code (evaluate.py + deps)..."
        scp -P $Port `
            "$projectRoot\DataHandler.py" `
            "$projectRoot\Main.py" `
            "$projectRoot\Model.py" `
            "$projectRoot\Params.py" `
            "$projectRoot\evaluate.py" `
            "${HostName}:${RemoteDir}/"
        scp -P $Port -r "$projectRoot\Utils" "${HostName}:${RemoteDir}/"
    }

    # Build eval-only pipeline script
    $evalStages = New-Object System.Collections.Generic.List[string]
    if (-not $SkipTeacher -and $TeacherCheckpoint -eq "") {
        $evalStages.Add("run_stage 'Eval Teacher' '$evalTeacherCmd' '$teacherOutputDir/evaluate.log' || true")
    }
    if (-not $SkipIntermediate) {
        $evalStages.Add("run_stage 'Eval Intermediate' '$evalMidCmd' '$midOutputDir/evaluate.log' || true")
    }
    if (-not $SkipStudent) {
        $evalStages.Add("run_stage 'Eval Student' '$evalStudentCmd' '$studentOutputDir/evaluate.log' || true")
    }
    $evalBlock = ($evalStages -join "`n")

    $pipelineScript = @"
#!/bin/bash
set -euo pipefail

mkdir -p '$teacherOutputDir' '$midOutputDir' '$studentOutputDir'

run_stage() {
  local stage_name="`$1"
  local cmd="`$2"
  local stage_log="`$3"
  echo "" | tee -a '$remoteLog'
  echo "============================================================" | tee -a '$remoteLog'
  echo "STAGE: `${stage_name}" | tee -a '$remoteLog'
  echo "START: `$(date -Is)" | tee -a '$remoteLog'
  echo "COMMAND:" | tee -a '$remoteLog'
  echo "`${cmd}" | tee -a '$remoteLog'
  echo "============================================================" | tee -a '$remoteLog'
  bash -lc "`${cmd}" 2>&1 | tee -a "`${stage_log}" | tee -a '$remoteLog'
  local status="`${PIPESTATUS[0]}"
  echo "FINISH: `$(date -Is) status=`${status}" | tee -a '$remoteLog'
  return "`${status}"
}

echo "LightReviewGnn EVAL-ONLY" | tee '$remoteLog'
echo "RunName: $RunName" | tee -a '$remoteLog'
echo "Dataset: $DatasetName ($datasetFolderName)" | tee -a '$remoteLog'
echo "Output: $remoteOutput" | tee -a '$remoteLog'

$evalBlock

echo "" | tee -a '$remoteLog'
echo "Evaluation complete: $remoteOutput" | tee -a '$remoteLog'
"@

    Write-Host "Creating eval pipeline script on remote..."
    $pipelineScript | ssh -p $Port $HostName "cat > $remoteOutput/run_eval.sh && chmod +x $remoteOutput/run_eval.sh"

    Write-Host "Starting remote tmux session: ${RunName}_eval"
    Invoke-Remote "tmux new-session -d -s ${RunName}_eval $remoteOutput/run_eval.sh"

    Write-Host ""
    Write-Host "Eval pipeline started. Watch logs:"
    Write-Host "  ssh -p $Port $HostName `"tail -f $remoteLog`""
    Write-Host ""
    Write-Host "Attach to tmux:"
    Write-Host "  ssh -p $Port $HostName `"tmux attach -t ${RunName}_eval`""
    Write-Host ""
    exit 0
}

$stageLines = New-Object System.Collections.Generic.List[string]
if (-not $SkipTeacher) {
    $stageLines.Add("run_stage '1/3 Teacher pretraining' '$teacherCmd' '$teacherOutputDir/teacher.log'")
} else {
    $stageLines.Add("echo 'Skipping teacher stage; using checkpoint: $teacherForMid' | tee -a '$remoteLog'")
}
if (-not $SkipIntermediate) {
    $stageLines.Add("run_stage '2/3 Intermediate KD' '$midCmd' '$midOutputDir/intermediate.log'")
} else {
    $stageLines.Add("echo 'Skipping intermediate stage; using checkpoint: $middleForStudent' | tee -a '$remoteLog'")
}
if (-not $SkipStudent) {
    $stageLines.Add("run_stage '3/3 Student pruning' '$studentCmd' '$studentOutputDir/student.log'")
    $stageLines.Add("run_stage 'Final student evaluation' '$evalStudentCmd' '$studentOutputDir/evaluate.log' || true")
} else {
    $stageLines.Add("echo 'Skipping student stage.' | tee -a '$remoteLog'")
}
$stageBlock = ($stageLines -join "`n")

$commandsText = @"
RunName: $RunName
DatasetName: $DatasetName
RemoteDataset: $remoteDataset
RemoteOutput: $remoteOutput

Common args:
$commonArgs

Teacher command:
$teacherCmd

Intermediate command:
$midCmd

Student command:
$studentCmd

Evaluation command:
$evalStudentCmd
"@

$pipelineScript = @"
#!/bin/bash
set -euo pipefail

mkdir -p '$teacherOutputDir' '$midOutputDir' '$studentOutputDir'

cat > '$remoteCommands' <<'COMMANDS_EOF'
$commandsText
COMMANDS_EOF

run_stage() {
  local stage_name="`$1"
  local cmd="`$2"
  local stage_log="`$3"
  echo "" | tee -a '$remoteLog'
  echo "============================================================" | tee -a '$remoteLog'
  echo "STAGE: `${stage_name}" | tee -a '$remoteLog'
  echo "START: `$(date -Is)" | tee -a '$remoteLog'
  echo "COMMAND:" | tee -a '$remoteLog'
  echo "`${cmd}" | tee -a '$remoteLog'
  echo "============================================================" | tee -a '$remoteLog'
  bash -lc "`${cmd}" 2>&1 | tee -a "`${stage_log}" | tee -a '$remoteLog'
  local status="`${PIPESTATUS[0]}"
  echo "FINISH: `$(date -Is) status=`${status}" | tee -a '$remoteLog'
  return "`${status}"
}

echo "LightReviewGnn remote pipeline" | tee '$remoteLog'
echo "RunName: $RunName" | tee -a '$remoteLog'
echo "Dataset: $DatasetName ($datasetFolderName)" | tee -a '$remoteLog'
echo "Output: $remoteOutput" | tee -a '$remoteLog'
echo "Commands file: $remoteCommands" | tee -a '$remoteLog'

$stageBlock

echo "" | tee -a '$remoteLog'
echo "Pipeline complete: $remoteOutput" | tee -a '$remoteLog'
"@

Write-Host "Creating pipeline script and command manifest on remote..."
$pipelineScript | ssh -p $Port $HostName "cat > $remoteOutput/run_pipeline.sh && chmod +x $remoteOutput/run_pipeline.sh"

Write-Host "Starting remote tmux session: $RunName"
Invoke-Remote "tmux new-session -d -s $RunName $remoteOutput/run_pipeline.sh"

Write-Host ""
Write-Host "Pipeline started."
Write-Host "Watch logs:"
Write-Host "  ssh -p $Port $HostName `"tail -f $remoteLog`""
Write-Host ""
Write-Host "Attach to tmux:"
Write-Host "  ssh -p $Port $HostName `"tmux attach -t $RunName`""
Write-Host ""
Write-Host "Download results when done:"
Write-Host "  .\scripts\lightreviewgnn_train.ps1 -HostName $HostName -Port $Port -RunName $RunName -DatasetName $DatasetName -DownloadOnly"
Write-Host ""
Write-Host "Command manifest:"
Write-Host "  $remoteCommands"
