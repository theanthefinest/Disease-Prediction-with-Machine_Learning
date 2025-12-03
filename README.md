# Disease Prediction with Machine Learning

This repository contains a simple disease-prediction project built with standard Python data-science tools. The project includes data preprocessing, exploratory analysis, a notebook for model development (`src/notebook/disease_prediction.ipynb`), and a Streamlit app for interactive predictions (`src/app/main.py`).

**Key features:**
- Train and evaluate text-based classifiers using TF-IDF + classical ML (SVM, Gradient Boosting).
- Preprocessing of symptom columns into a single text field.
- Notebook with visualizations and model evaluation.
- Lightweight Streamlit UI to input symptoms and get a predicted disease, description, and precautions.

**Requirements:**
- Python 3.8+ (3.8–3.11 recommended)
- See `requirements.txt` for the full list of Python packages.

**Quickstart (local)**
1. Create and activate a virtual environment (recommended):

	- macOS / Linux:

	  ```bash
	  python3 -m venv .venv
	  source .venv/bin/activate
	  ```

	- Windows (PowerShell):

	  ```powershell
	  python -m venv .venv
	  .\.venv\Scripts\Activate.ps1
	  ```

2. Install dependencies:

	```bash
	pip install -r requirements.txt
	```

3. Run the Streamlit app (from repository root):

	```bash
	streamlit run src/app/main.py
	```

4. Open the notebook for experimentation:

	```bash
	jupyter notebook src/notebook/disease_prediction.ipynb
	```

**Project structure (important files):**
- `src/app/main.py` — Streamlit UI entrypoint.
- `src/notebook/disease_prediction.ipynb` — EDA and model development notebook.
- `src/data/dataset.csv` — Main dataset of symptoms and diseases.
- `src/data/symptom_Description.csv` — Disease descriptions used by the app.
- `src/data/symptom_precaution.csv` — Precautions used by the app.

**Notes & tips**
- The notebook expects the dataset to be present in `src/data/`. If you move the data, update the CSV paths in the notebook or the app.
- The notebook demonstrates TF-IDF vectorization, linear SVM and Gradient Boosting pipelines, and basic evaluation. It may contain interactive cells that assume running in a Jupyter environment.
- If you see any missing imports in the notebook (e.g., `contingency_matrix`), install `statsmodels` and `scikit-learn` as shown in `requirements.txt`.