"""Self-contained Kaggle notebook (code is embedded because the repository copy may be older). python make_notebook.py OUT.ipynb"""
import base64, io, json, os, sys, tarfile
H = os.path.dirname(os.path.abspath(__file__))
b = io.BytesIO()
with tarfile.open(fileobj=b, mode="w:gz") as t:
    for f in ("data.py", "model.py", "train.py", "evaluate.py", "fetch.py", "folds.json", "run_kaggle.sh"):
        t.add(f"{H}/{f}", f)
code = f'''import base64, io, os, subprocess, tarfile, torch
assert torch.cuda.device_count() == 2, "Sagdaki ayarlardan Accelerator: GPU T4 x2 sec ve Internet'i ac"
os.makedirs("/kaggle/temp/kod", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{base64.b64encode(b.getvalue()).decode()}"))).extractall("/kaggle/temp/kod")
subprocess.run(["bash", "/kaggle/temp/kod/run_kaggle.sh", "/kaggle/temp/avid", "/kaggle/working/runs", "12"], check=True)'''
md = "# AVID: arızaya dayanıklı tespit + dron/kuş sınıflandırma\nGPU T4 x2, Internet açık. Girdi eklemek gerekmez. 5 model x 4 sahne ayrımı, model başına 12 dakika."
cell = lambda k, s: dict(cell_type=k, metadata={}, source=s, **({"outputs": [], "execution_count": None} if k == "code" else {}))
json.dump(dict(cells=[cell("markdown", md), cell("code", code)], nbformat=4, nbformat_minor=5,
     metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), kaggle=dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True))),
     open(sys.argv[1], "w"))
