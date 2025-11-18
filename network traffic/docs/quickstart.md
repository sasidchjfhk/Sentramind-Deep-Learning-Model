# Advanced Network IDS - Quickstart

This guide walks you through running the full IDS pipeline end-to-end.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Prepare data

Example for CICIDS2017-style CSV:

```bash
python scripts/prepare_data.py \
  --input data/raw/cicids2017.csv \
  --output data/processed/cicids2017 \
  --dataset-type cicids2017 \
  --config configs/advanced_model.yaml
```

This will produce:

- `train.csv`, `val.csv`, `test.csv` in `data/processed/cicids2017/`
- `metadata.json`, `feature_names.txt`
- `class_distribution.png`, `dataset_summary.txt`

Update `configs/advanced_model.yaml` to point at these files:

```yaml
data:
  train_csv: "data/processed/cicids2017/train.csv"
  val_csv: "data/processed/cicids2017/val.csv"
  test_csv: "data/processed/cicids2017/test.csv"
```

## 3. (Optional) Self-supervised pretraining

```bash
python scripts/pretrain.py --config configs/advanced_model.yaml
```

After pretraining, set in the config:

```yaml
pretraining:
  enabled: false
  pretrained_path: "runs/ids_experiment_pretrained/pretrained_model.pt"
```

## 4. Supervised training

```bash
python scripts/train.py --config configs/advanced_model.yaml
```

Training outputs:

- Checkpoints and logs under `runs/ids_advanced_model/`
- Best model: `runs/ids_advanced_model/best_model.pt`
- Basic metrics in `results.json`

## 5. Comprehensive evaluation

```bash
python scripts/evaluate.py \
  --model runs/ids_advanced_model/best_model.pt \
  --config configs/advanced_model.yaml \
  --output evaluation_results
```

Artifacts:

- `evaluation_results/evaluation_report.html` – full HTML report
- `evaluation_results/confusion_matrix.png`
- `evaluation_results/temporal_performance.png`
- `evaluation_results/results.json`

## 6. Benchmark against baselines

```bash
python scripts/benchmark.py \
  --model runs/ids_advanced_model/best_model.pt \
  --config configs/advanced_model.yaml \
  --output benchmark_results.json
```

Output:

- Console summary comparing your model vs RandomForest / GradientBoosting / LogisticRegression
- `benchmark_results.json` with metrics and throughput

## 7. One-command full pipeline

```bash
python scripts/run_full_pipeline.py --config configs/advanced_model.yaml
```

This will run:

1. Pretraining (unless `--skip-pretrain`)
2. Training
3. Evaluation (unless `--skip-eval`)
4. Benchmarking (unless `--skip-benchmark`)

## 8. Inference on new traffic

Use the prediction script to run the trained model on new flow CSVs:

```bash
python scripts/predict.py \
  --model runs/ids_advanced_model/best_model.pt \
  --data data/new_flows.csv \
  --output predictions.csv \
  --explain
```

This will:

- Add `attack_probability` and `is_attack` columns
- Optionally create SHAP-based explanations for selected samples.
