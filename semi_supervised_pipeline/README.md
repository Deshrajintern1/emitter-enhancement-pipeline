# Semi-Supervised Emitter Enhancement Pipeline

This folder contains a clean, isolated workflow for semi-supervised learning:

- `data/`: Place your labeled (obs1.csv) and mock (unlabeled) data here
- `scripts/`: All code for supervised, unsupervised, and semi-supervised steps
- `results/`: Outputs, models, and visualizations

## Steps
1. Supervised model training on labeled data
2. Unsupervised clustering and prototype matching on mock data
3. Pseudo-labeling and incremental retraining
4. Evaluation and visualization

You can safely experiment here without affecting your main project.

## Running the Complete Pipeline

1. **Set up the environment**:
   - Make sure you have activated the virtual environment: `venv`.
   - Install required packages if needed (see below).

2. **Prepare your data**:
   - Place labeled data (`obs1_with_radar_id.csv`) and mock data (`MockUp-Dist-1.csv`) in the `data/` folder.

3. **Run the pipeline**:
   - Execute the main pipeline script:
     ```powershell
     python pipeline.py
     ```
   - This will automatically run all steps: supervised training, clustering, prototype matching, pseudo-labeling, incremental retraining, and visualization.

4. **Outputs**:
   - Results, models, and visualizations will be saved in the `results/` folder.

## Requirements
- Python 3.12+
- Install dependencies (if not already installed):
  ```powershell
  pip install -r requirements.txt
  ```

## Notes
- All scripts are orchestrated by `pipeline.py`.
- You can run individual scripts in the `scripts/` folder for debugging or custom workflows.