Quick setup (Windows, PowerShell)

1. Create the conda environment (Python 3.8):

```powershell
conda create -n cryptoAI python=3.8 -y
conda activate cryptoAI
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

2. Run the notebook interactively:

```powershell
conda activate cryptoAI
jupyter notebook [name].ipynb
```