# SynPathLM

SynPathLM is a Transformer-based large language model for end-to-end prediction of inorganic material synthesis pathways. The model can accomplish the following tasks based on the chemical formula of the target material (optionally combined with precursor information):

- **Precursor Recommendation**: Predict the precursor combination (including chemical formulas and stoichiometries) required to synthesize the target material.
- **Reaction Type Classification**: Distinguish between three typical synthesis routes: solid-state synthesis, sol-gel synthesis, and solution-based synthesis.
- **Synthesis Condition Prediction**: Predict the temperatures of key heat treatment steps (calcination and sintering) in solid-state reactions.

This repository contains the complete code for training, evaluating, and using SynPathLM, enabling the reproduction of all experiments in the paper *Predicting Inorganic Material Synthesis Pathways based on Language Models*. The model definition, training, and inference code are adapted from implementations of [nanoGPT](https://github.com/karpathy/nanoGPT) and [CrystaLLM](https://github.com/lantunes/CrystaLLM).

## Getting Started

### Environment Setup

- Python ≥ 3.9
- PyTorch ≥ 2.0.1

It is recommended to create an independent environment using conda:

```
conda env create -f environment.yml
conda activate synpathlm
```

Or create it manually:

```
python -m venv synpathlm_venv
source synpathlm_venv/bin/activate
```

### Installing Dependencies

After cloning this repository, run the following command from the root directory:

```
pip install -r requirements.txt
```

If PyTorch 2.0.1 is not already present in your environment, please install the appropriate version following the instructions on the [PyTorch official website](https://pytorch.org/get-started/locally/).

## Data Acquisition
The full datasets used in the paper are available online. Data must be downloaded to an appropriate data folder before and preprocessed before any of the notebooks can be run. The data used in this work is from the following papers:

- Kononova, O., Huo, H., He, T., Rong Z., Botari, T., Sun, W., Tshitoyan, V. and Ceder, G. Text-mined dataset of inorganic materials synthesis recipes. Sci Data 6, 203 (2019). (https://doi.org/10.1038/s41597-019-0224-1)
Github link to dataset: (https://github.com/CederGroupHub/text-mined-synthesis_public)
- Wang, Z., Kononova, O., Cruse, K., He, T., Huo, H., Fei, Y., Zeng, Y., Sun, Y., Cai, Z., Sun, W. and Ceder, G. Dataset of solution-based inorganic materials synthesis procedures extracted from the scientific literature. Sci Data 9, 231 (2022). (https://doi.org/10.1038/s41597-022-01317-2)
Github link to dataset: (https://github.com/CederGroupHub/text-mined-solution-synthesis_public)

## Model Training

To train the model, use the `bin/train.py` script. The training script expects the path to a directory containing the tokenized and encoded dataset. This directory is expected to contain the following files:

- `train.bin`: binary file containing the encoded training tokens produced during the tokenization step (required)
- `val.bin`: binary file containing the encoded validation tokens produced during the tokenization step (required if `validate` is `True`, else optional)
- `starts.pkl`: sorted Python list of start indices for the training set sequences (optional)
- `starts_val.pkl`: sorted Python list of start indices for the validation set sequences (optional)

## Making Predictions with the Model

Given the chemical formula of the target material, use the trained language model to autoregressively generate the precursor sequence, reaction type, and reaction conditions.

1. Construct a prompt file (refer to `synpathlm/code/make_prompt.ipynb`).

2. Run the sampling script:

   ```
   python synpathlm/code/sample.py \
       out_dir=outs/v1 \
       input_csv=prompts.csv \
       output_csv=generated_samples.csv \
       num_samples=10 \
       max_new_tokens=100 \
       temperature=0.8 \
       top_k=10 
   ```

## Evaluating the Model

We provide a series of evaluation scripts to reproduce the metrics reported in the paper.

### Precursor Recommendation Evaluation

Calculate Top‑k exact match accuracy using `outs/eval_precursors.ipynb`.

### Reaction Classification Evaluation

Calculate weighted Precision, Recall, and F1 score using `synpathlm/classification/process.ipynb`.

### Temperature Prediction Evaluation

Calculate MAE, RMSE, and R² using `synpathlm/regression/synpathlm-b/evaluate.py`.
