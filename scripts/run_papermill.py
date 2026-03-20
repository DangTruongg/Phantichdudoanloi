import subprocess
import sys
from pathlib import Path

def run_notebooks():
    notebooks = [
        'notebooks/01_eda.ipynb',
        'notebooks/02_preprocess_feature.ipynb',
        'notebooks/03_mining_or_clustering.ipynb',
        'notebooks/04_modeling.ipynb',
        'notebooks/04b_semi_supervised.ipynb',
        'notebooks/05_evaluation_report.ipynb'
    ]
    
    output_dir = Path('outputs/notebooks')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("Running Notebooks with Papermill")
    print("="*60)
    
    for i, notebook in enumerate(notebooks, 1):
        output_notebook = output_dir / f"{notebook.split('/')[-1]}"
        
        print(f"\n[{i}/{len(notebooks)}] Running {notebook}...")
        
        try:
            cmd = [
                sys.executable, '-m', 'papermill',
                notebook,
                str(output_notebook),
                '-p', 'config_path', 'configs/params.yaml'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                print(f"✓ {notebook} completed")
            else:
                print(f"✗ {notebook} failed")
                print(result.stderr)
        
        except subprocess.TimeoutExpired:
            print(f"✗ {notebook} timed out")
        except Exception as e:
            print(f"✗ {notebook} error: {e}")
    
    print("\n" + "="*60)
    print("Notebook execution completed")
    print(f"Output notebooks saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    try:
        run_notebooks()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
