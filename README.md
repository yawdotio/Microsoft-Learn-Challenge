# LLM Project with PyTorch and Azure ML

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data processing modules
│   ├── models/            # Model architectures
│   ├── training/          # Training scripts
│   ├── evaluation/        # Evaluation utilities
│   └── utils/             # Utility functions
├── notebooks/             # Jupyter notebooks
│   ├── eda/              # Exploratory data analysis
│   ├── experiments/      # Model experiments
│   └── evaluation/       # Results analysis
├── configs/               # Configuration files
├── data/                  # Data directory
│   ├── raw/              # Raw data
│   ├── processed/        # Processed data
│   └── external/         # External datasets
├── models/                # Saved models
├── azure/                 # Azure ML specific files
├── tests/                 # Unit tests
└── requirements.txt       # Python dependencies
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure Azure ML (if using):
- Update `azure/config.json` with your workspace details
- Ensure you have Azure CLI installed and configured

## Usage

### Data Processing
```bash
python src/data/preprocess.py --input data/raw --output data/processed
```

### Training
```bash
python src/training/train.py --config configs/train_config.yaml
```

### Azure ML Training
```bash
python azure/submit_training.py --config configs/azure_config.yaml
```

## Notebooks

- `notebooks/eda/01_data_exploration.ipynb` - Initial data exploration
- `notebooks/experiments/` - Model experiments and prototyping
- `notebooks/evaluation/` - Model evaluation and analysis
