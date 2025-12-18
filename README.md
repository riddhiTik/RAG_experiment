# RAG Experiment - Gender Bias in Information Retrieval

This repository contains experiments exploring Retrieval-Augmented Generation (RAG) systems using the TREC Gender 2022 dataset.

## Project Structure

```
RAG Experiment/
├── baseline_experiment/        # Main baseline RAG experiment
│   ├── baseline_RAG.py        # Core RAG pipeline implementation
│   ├── baseline_trial_results.csv
│   └── test_load.py
├── data/                      # Dataset directory
│   └── trec_gender_2022.csv  # TREC Gender dataset
├── baseline_results_all_seeds.csv   # Aggregated results
├── baseline_results_seed42.csv      # Results with seed 42
└── baseline_results_seed99.csv      # Results with seed 99
```

## Features

- **Retrieval-Augmented Generation (RAG)** pipeline using ChromaDB for vector storage
- **TREC Gender 2022 Dataset** for gender bias analysis
- **Baseline experiments** comparing RAG vs. non-RAG approaches
- **Multiple random seeds** for reproducibility testing

## Requirements

Install dependencies:

```bash
pip install pandas chromadb openai python-dotenv
```

## Setup

1. **Clone this repository**
```bash
git clone <your-repo-url>
cd RAG-Experiment
```

2. **Set up environment variables**

Create a `.env` file in the project root (or in `baseline_experiment/`) with your OpenAI API key:

```
OPENAI_API_KEY=your_api_key_here
```

3. **Ensure dataset is available**

Place the TREC Gender 2022 dataset CSV in the `data/` folder.

## Usage

### Running the Baseline Experiment

```bash
cd baseline_experiment
python baseline_RAG.py
```

This will:
- Load the TREC Gender 2022 dataset
- Build a ChromaDB vector store collection
- Run experiments comparing RAG and non-RAG approaches
- Save results to CSV files

## Dataset

This project uses the **TREC Gender 2022** dataset which contains:
- Questions (q_id, q_text)
- Documents with gender labels (male/female)
- Document titles and first sentences
- Used for analyzing gender bias in information retrieval systems

**Note:** The `trec_gender_2022.csv` file is not included in this repository due to its size. Please download it separately and place it in the `data/` folder before running the experiments.

## Results

Results are saved as CSV files with the following information:
- Trial ID and scenario
- Question text and IDs
- Male and female document titles
- Ground truth labels
- Model predictions (with and without RAG)
- Correctness metrics
- Random seed used

## Notes

- The `rag_db/` folders are gitignored as they contain generated ChromaDB files
- `.env` files are gitignored to protect API keys
- Large result files may need to be regenerated locally

## License

[Add your license here]

## Contributors

[Add your name/details here]

