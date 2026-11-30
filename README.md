# Bison

Bison predicts transcriptional responses to unseen compounds across datasets with different gene panels. It uses a shared gene representation and two discrete diffusion models to combine a context-dependent response with a compound-specific effect. [Bison paper](https://arxiv.org/abs/2609.32467)

## Repository layout

- [`bison/models`](bison/models/) contains the DLMs and rank-32 chemical field.
- [`bison/data`](bison/data/) and [`bison/tokenizers`](bison/tokenizers/) contain the benchmark preparation and tokenizer code.
- [`workflows/shared`](workflows/shared/) contains training and inference for the shared-response branch.
- [`workflows/molecular`](workflows/molecular/) contains training and inference for the molecular-effect branch and combines the two predictions.
- [`configs`](configs/) holds the shared training configuration.

## 1. Set up the environment

The reference training environment uses Linux (x86-64), Python **3.10.20**, PyTorch **2.6.0+cu124**, CUDA **12.4**, NumPy **1.26.4**, and pandas **1.5.3**. Use a CUDA-capable NVIDIA GPU and a driver that supports CUDA 12.4 for training.

```bash
git clone https://github.com/XYxiyang/bison.git
cd bison

conda create -n bison -c conda-forge python=3.10.20 pip -y
conda activate bison
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==1.26.4 pandas==1.5.3 huggingface_hub
```

## 2. Download the data

All eight datasets used by Bison come from Chem-PerturBridge. Download the processed expression AnnData files for OP3, Sci-Plex3, Tahoe, Novartis, VCPI-0001, VCPI-0002, and the two LINCS L1000 phases. The command below pins the upstream release and downloads about 11.3 GB. Dataset provenance and attribution are listed in the [Chem-PerturBridge data card](https://huggingface.co/datasets/theislab/chem-perturbridge).

```bash
hf download theislab/chem-perturbridge \
  op3/op3_standardized_processed.h5ad \
  sciplex/srivatsan20_sciplex3_processed.h5ad \
  tahoe/tahoe_processed.h5ad \
  novartis_batch_2500/novartis_standardized_processed.h5ad \
  vcpi_0001/vcpi_0001_standardized_processed.h5ad \
  vcpi_0002/vcpi_0002_standardized_processed.h5ad \
  l1000_phase1/l1000_phase1_level3_deg_ready_landmark_processed.h5ad \
  l1000_phase2/l1000_phase2_level3_deg_ready_landmark_processed.h5ad \
  --repo-type dataset \
  --revision 6c54c8eb0321cceff4f888c54e199077d055e20b \
  --local-dir data/chem-perturbridge
```

To start with a single dataset, keep only the OP3 file in the command above.

## 3. Prepare the benchmark inputs

Bison holds out compounds globally across datasets. Use the same compound-to-split assignment across all eight datasets. The six count-based datasets use native full-gene and highly variable gene panels, and both L1000 phases use their landmark gene panels. The [benchmark protocol](https://arxiv.org/html/2609.32467v1#S3.SS1) describes the split and control matching.

The downloaded `.h5ad` files are the expression inputs. The materialization script uses the Bison split definitions and gene-panel manifests to build benchmark inputs. [Materialization script](bison/data/materialize_unseen_drug.py)

Point `BISON_IMPORT_ROOT` to the benchmark bundle containing the prepared panels, R2 and Phase 1 recipes, training schedule, and frozen tokenizer. The runtime uses `bundle_source_receipt.json` from that directory, or the file set in `BISON_SOURCE_RECEIPT`. [Runtime configuration](workflows/shared/runtime.py)

## 4. Train the two branches

Run from the repository root on one node with eight GPUs. Train the shared-response branch, then provide the shared checkpoint as the starting checkpoint for the molecular-effect branch. Set `MOLECULAR_SCHEDULE_START` to the starting index in the prepared schedule and choose the step count and validation interval. [Shared training](workflows/shared/training/train_shared.py) · [Molecular training](workflows/molecular/training/train_molecular.py)

```bash
export BISON_IMPORT_ROOT=/path/to/bison-benchmark-bundle
torchrun --standalone --nproc_per_node=8 --module \
  workflows.shared.training.train_shared --output runs/shared

DATASETS=op3,sciplex,vcpi_0001,vcpi_0002,novartis_batch_2500,tahoe,l1000_phase1,l1000_phase2
torchrun --standalone --nproc_per_node=8 --module \
  workflows.molecular.training.train_molecular \
  --checkpoint "${SHARED_CHECKPOINT}" --datasets "$DATASETS" \
  --schedule-start "${MOLECULAR_SCHEDULE_START}" \
  --steps "${MOLECULAR_STEPS}" --val-every "${MOLECULAR_VAL_EVERY}" \
  --run-dir runs/molecular
```

## 5. Run inference

Use the two trained checkpoints and select the same dataset and split for both branches. Composition writes the predicted expression, row indices, and gene indices for each native view. [Shared inference](workflows/shared/inference/predict_shared.py) · [Molecular inference](workflows/molecular/inference/predict_molecular.py) · [Composition](workflows/molecular/inference/compose.py)

```bash
python -m workflows.shared.inference.predict_shared \
  --checkpoint "${SHARED_CHECKPOINT}" --dataset op3 --split test --out predictions/shared
python -m workflows.molecular.inference.predict_molecular \
  --checkpoint "${MOLECULAR_CHECKPOINT}" --dataset op3 --split test --out predictions/molecular
python -m workflows.molecular.inference.compose \
  --dataset op3 --shared predictions/shared --molecular predictions/molecular --output predictions/final
```
