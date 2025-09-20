"""
Main pipeline script for semi-supervised emitter enhancement.

Steps:
1. Supervised model training on labeled data
2. Unsupervised clustering and prototype matching on mock data
3. Pseudo-labeling and incremental retraining
4. Evaluation and visualization

This script orchestrates the workflow using existing scripts and functions.
"""
import subprocess
import sys
import os

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), 'scripts')

# Helper to run a script
def run_script(script_name):
    script_path = os.path.join(SCRIPTS_DIR, script_name)
    print(f"\n--- Running {script_name} ---")
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"Script {script_name} failed.")

if __name__ == "__main__":
    # 1. Supervised model training
    run_script('train_supervised.py')

    # 2. Unsupervised clustering and visualization
    run_script('cluster_and_visualize_mock.py')
    run_script('visualize_mock_clusters.py')

    # 3. Prototype matching and pseudo-labeling
    run_script('prototype_matching_and_pseudolabel.py')

    # 4. Incremental retraining
    run_script('incremental_retrain.py')

    # 5. Test and analyze incremental predictions
    run_script('test_mock_incremental.py')
    run_script('analyze_mock_incremental.py')
    run_script('visualize_mock_incremental_predictions.py')
    run_script('visualize_mock_incremental_emitters.py')

    print("\nPipeline completed successfully.")
