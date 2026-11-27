# ReTMF

Code for **ReTMF** (Reference-preserving Transformer with Multimodal Fusion), the forecasting model of the paper

> **Uncertainty-Aware Multimodal Learning for Cold-Start Demand Forecasting and Inventory Decision-Making in Fashion Retail** (under review)

ReTMF forecasts the first weeks of sales of a new fashion product using only information available before launch:

- the product image
- a short attribute text (color, fabric, category)
- the launch timing
- the Google Trends of the product attributes over the year before launch

The text embedding anchors a two-stage pairwise fusion that keeps every unimodal embedding next to the fused ones. An autoregressive Transformer decoder then attends to the encoded trends.

## Installation

```bash
conda create -n retmf python=3.10 -y
conda activate retmf
pip install -r requirements.txt
```

`requirements.txt` pins the versions the code was verified with. That includes PyTorch 2.8.0, whose default wheels target CUDA 12.8. For another CUDA version, install the matching PyTorch build first (https://pytorch.org).

## Data

The datasets are not redistributed here. Download them from the official repositories:

- VISUELLE: https://github.com/HumaticsLAB/GTM-Transformer
- VISUELLE 2.0: https://github.com/HumaticsLAB/visuelle2.0-code

Place them as follows:

```
data/
├── visuelle/    train.csv  test.csv  gtrends.csv  normalization_scale.npy  images/
└── visuelle2/   stfore_train.csv  stfore_test.csv  vis2_gtrends_data.csv  stfore_sales_norm_scalar.npy  images/
```

## 1. Extract the frozen embeddings

```bash
python extract_embeddings.py --dataset visuelle
python extract_embeddings.py --dataset visuelle2
```

The script writes `embeddings/<dataset>/vision_pooled.npz`, one FashionSigLIP image vector per product. For VISUELLE 2.0 it also writes `text_bert.npz`, the BERT [CLS] vector of each product's attribute text. On VISUELLE the frozen BERT runs inside the model instead.

On first use, the script downloads `Marqo/marqo-fashionSigLIP` and `bert-base-uncased` from Hugging Face. Extraction takes a few minutes per dataset on one GPU.

## 2. Train

```bash
python train.py --dataset visuelle  --trend_len 52 --seed 7
python train.py --dataset visuelle  --trend_len 28 --seed 7
python train.py --dataset visuelle2 --trend_len 52 --seed 7
```

The trend input is the number of Google Trends weeks the model receives. With 28 weeks the model uses the first 28 weeks of the 52-week window before release, following the GTM-Transformer data pipeline. On VISUELLE 2.0 the task is new-product demand per product and store.

The paper uses seeds 7, 11, 42, 99, 123, 777 and 2025, reported there as seeds 1 to 7. Each run uses the following settings:

- 100 epochs with batch size 64
- MSE loss
- Adafactor with relative step sizes

As in GTM-Transformer, the test split is passed as the validation set, and the epoch with the lowest validation MAE is kept. To select the epoch without the test split, add `--val_split 0.1`: the most recently released 10% of the training products are held out for selection and the model trains on the rest. `--holdout_calibration` excludes the most recently released 20% of the training products from training, as for the calibrated ordering rules of Section 4.6; selection then still monitors the test split, as in the paper. The selected weights are written to `checkpoints_retrained/<dataset>_in<T>[_calib][_val]/seed<S>.pth`.

GPU training is not bitwise deterministic, so repeated runs differ slightly. Use `--wandb_project <name>` to log to Weights & Biases instead of CSV files.

## 3. Evaluate

```bash
python evaluate.py --dataset visuelle  --ckpt checkpoints_retrained/visuelle_in52
python evaluate.py --dataset visuelle  --ckpt checkpoints_retrained/visuelle_in28
python evaluate.py --dataset visuelle2 --ckpt checkpoints_retrained/visuelle2_in52
```

The script prints MAE and WAPE for each model in the folder, the mean ± sd over the models, and the ensemble that averages their forecasts. Add `--output forecasts.csv` to save the ensemble forecast and each model's forecast for every product and week.

## 4. Order quantities and newsvendor cost (Section 4.6)

`decision.py` turns the forecasts of several models into order quantities and evaluates them with the newsvendor cost of the paper. For a critical ratio CR, a product costs CR / (1 − CR) per unit of unmet demand and 1 per unit left over, on the total demand over the forecast horizon. The calibrated rules are fitted on the most recently released 20% of the training products, which models trained with `--holdout_calibration` never saw. Write the forecasts of these models for the test products and for the calibration products, then run the script:

```bash
python evaluate.py --dataset visuelle --ckpt checkpoints_retrained/visuelle_in52_calib --output test_in52.csv
python evaluate.py --dataset visuelle --ckpt checkpoints_retrained/visuelle_in52_calib --split calibration --output calib_in52.csv
python decision.py --forecasts test_in52.csv --calibration calib_in52.csv
```

For CR = 0.8, 0.9 and 0.95 the script prints the cost index of every rule (the mean order of the same models = 100) and the coverage, the share of test products whose demand is at or below the order. Without `--calibration` the script reports the rules that need no calibration (mean order, raw seed quantile, raw item-level normal). `--cr` sets the critical ratios.

## Repository structure

```
retmf/model.py         ReTMF model (encoders, pairwise fusion, autoregressive decoder)
retmf/data.py          VISUELLE and VISUELLE 2.0 datasets
extract_embeddings.py  frozen FashionSigLIP and BERT embeddings
train.py               training
evaluate.py            per-model and ensemble evaluation, forecast export
decision.py            order quantities and newsvendor cost (Section 4.6)
```

## Environment of the paper

The paper's models were trained on an RTX 4090 with the following stack:

- Python 3.10
- PyTorch 2.5.1
- PyTorch Lightning 2.4.0
- transformers 4.46.0
- open_clip_torch 3.3.0

The code was also run in a fresh environment built from `requirements.txt` on an RTX PRO 6000 (Blackwell).

## Citation

Citation details will be added when the paper is published.

## License and acknowledgements

The code is released under the MIT License (see `LICENSE`). Parts of the data pipeline, the trend encoder and the decoder are derived from [GTM-Transformer](https://github.com/HumaticsLAB/GTM-Transformer) (MIT License, © 2021 HumaticsLAB). The VISUELLE 2.0 loader follows the official [VISUELLE 2.0 code](https://github.com/HumaticsLAB/visuelle2.0-code). The datasets are subject to their own terms of use.

We thank the authors of VISUELLE, VISUELLE 2.0, GTM-Transformer, [Marqo-FashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) and [BERT](https://huggingface.co/bert-base-uncased).
