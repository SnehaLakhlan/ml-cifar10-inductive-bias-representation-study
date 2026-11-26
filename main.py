import subprocess
import sys

files = [
    "data.py",
    "mlp_experiments.py",   
    "cnn_vs_mlp.py",        
    "autoencoders.py",      
    "svm_kmeans_clustering.py",       
]

for f in files:
    print(f"\n===== Running {f} =====")
    subprocess.run([sys.executable, f], check=True)

print("\nAll done")