# MEP Multi-Task CNN Analyzer

A complete PyQt5 desktop application for training and deploying a multi-task 1-D Convolutional Neural Network that simultaneously:

- **Classifies** MEP (Motor Evoked Potential) signal quality → Good / Noisy / Artifact
- **Regresses** continuous MEP parameters → onset, offset, amplitude, duration, latency

## Project Structure

```
MEPNet Analyzer/                # Root project folder
├── run.py                      # Application entry point
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── mep_analyzer/               # Python package
│   ├── __init__.py
│   ├── core/                   # Backend logic (no GUI dependency)
│   │   ├── __init__.py
│   │   ├── data_loader.py      # Parquet + Zarr data loader
│   │   ├── model.py            # MEPMultiTaskCNN (PyTorch)
│   │   ├── trainer.py          # Training loop + evaluation
│   │   └── predictor.py        # Inference wrapper
│   │
│   ├── gui/                    # PyQt5 interface
│   │   ├── __init__.py
│   │   ├── main_window.py      # Main window with tab layout
│   │   ├── widgets.py          # Shared styled widgets + stylesheet
│   │   ├── workers.py          # QThread workers for async tasks
│   │   ├── tab_data.py         # Tab 1: Load & explore data
│   │   ├── tab_train.py        # Tab 2: Configure & train model
│   │   └── tab_predict.py      # Tab 3: Run predictions
│   │
│   └── utils/                  # Plotting and file utilities
│       └── __init__.py
│
├── data/                       # Place your .parquet and .zarr files here
├── models/                     # Saved model weights go here
└── outputs/                    # Training outputs (plots, CSVs, scalers)
```

## Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### GPU Support

If you have an NVIDIA GPU, install the CUDA-enabled version of PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Usage

### Launch the GUI

```bash
python run.py
```

### Workflow

1. **Data Tab** — Select your `.parquet` metadata file and `.zarr` array store, then click **Load Data**. The summary table shows dataset statistics and quality distribution.

2. **Train Tab** — Adjust hyperparameters (epochs, batch size, learning rate, test split), choose an output folder, and click **Train Model**. Training runs in a background thread with live progress and log updates. When finished, evaluation metrics appear in the results table. Click **Save Plots** to generate training curves, confusion matrix, and parameter correlation charts.

3. **Predict Tab** — Point to saved model artefacts (`best_mep_model.pth`, `mep_param_scaler.pkl`, `model_info.pkl`), click **Load Model**, then **Predict from Dataset**. Results appear in a table; click any row to view the waveform. Export all predictions to CSV with one click.

## Data Format

The application expects:

- **Parquet file** — One row per channel-epoch with columns:
  - `level_*` hierarchy columns (participant, session, condition, etc.)
  - `epoch` and `channel` identifiers
  - `manual_mep_quality` (Good / Noisy / Artifact)
  - MEP parameter columns (onset_ms, offset_ms, amplitude, duration, latency, etc.)

- **Zarr store** — An `arrays` group keyed by `{combo_hash}_epoch_{N}`, each entry a 2-D array of shape `(n_channels, n_samples)`.

## Model Architecture

```
Input (1, signal_length)
  → Conv1d(1→32, k=7, s=2) + BN + ReLU + MaxPool
  → Conv1d(32→64, k=5, s=2) + BN + ReLU + MaxPool
  → Conv1d(64→128, k=3) + BN + ReLU
  → AdaptiveAvgPool1d(1)  → (128,)
  ├── Regression Head  → Linear(128→64) → ReLU → Dropout → Linear(64→N_params)
  └── Classification Head → Linear(128→32) → ReLU → Dropout → Linear(32→3)
```

Training uses combined MSE (regression) + CrossEntropy (classification) loss with Adam optimizer and ReduceLROnPlateau scheduler. Regression targets are z-score normalised with a fitted StandardScaler.

## License

This project is provided as-is for research and educational purposes.
