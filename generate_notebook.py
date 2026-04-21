"""
generate_notebook.py
Reads the actual local source files and builds a Colab notebook.
Each source file gets its own %%writefile cell so Colab creates the
correct directory structure before running train.py.
"""

import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pacman-rl')


def read(rel_path):
    with open(os.path.join(BASE, rel_path), 'r', encoding='utf-8') as f:
        return f.read()


def code_cell(source: str) -> dict:
    """Colab code cell from a plain string."""
    lines = source.split('\n')
    src   = [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": src}


def md_cell(text: str) -> dict:
    lines = text.strip().split('\n')
    src   = [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines else [])
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def writefile_cell(colab_path: str, content: str) -> dict:
    """
    Create a %%writefile cell.
    The magic directive MUST be the very first line with no leading whitespace.
    """
    return code_cell(f"%%writefile {colab_path}\n{content}")


# ── Cells ─────────────────────────────────────────────────────────────────────

TITLE = """\
# Pac-Man RL v5 — NoisyNet + N-Step + PER + 4-Ghost Curriculum
Auto-generated from local source files. Just hit **Runtime → Run All**.
"""

SETUP = """\
import subprocess, os, sys
subprocess.run([sys.executable, '-m', 'pip', 'install',
                'torch', 'numpy', 'matplotlib', 'gymnasium', '-q'])
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')
if DEVICE == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    print('WARNING: No GPU found - go to Runtime > Change runtime type > GPU')

os.makedirs('env',               exist_ok=True)
os.makedirs('agent',             exist_ok=True)
os.makedirs('utils',             exist_ok=True)
os.makedirs('results/checkpoints', exist_ok=True)
print('Dirs ready.')
"""

RUN_TRAIN = """\
import subprocess, sys
result = subprocess.run([sys.executable, '-u', 'train.py'], capture_output=False)
print('Exit code:', result.returncode)
"""

RUN_PLOT = """\
import subprocess, sys, os, matplotlib.pyplot as plt, matplotlib.image as mpimg

subprocess.run([sys.executable, 'plot_metrics.py'])

for fname in ['results/training_curves_v5.png',
              'results/training_curves_.png',
              'results/training_metrics_v4.png']:
    if os.path.exists(fname):
        img = mpimg.imread(fname)
        plt.figure(figsize=(20, 11))
        plt.imshow(img)
        plt.axis('off')
        plt.show()
        break
else:
    print('No plot image found yet.')
"""

DOWNLOAD = """\
from google.colab import files
import os

to_download = [
    'results/ddqn_final.pt',
    'results/metrics_v5.npy',
    'results/training_curves_v5.png',
]

for fname in to_download:
    if os.path.exists(fname):
        print(f'Downloading {fname} ...')
        files.download(fname)
    else:
        print(f'SKIP (not found): {fname}')

print('Done.')
"""

# ── Build notebook ────────────────────────────────────────────────────────────

cells = [
    md_cell(TITLE),

    md_cell("## Step 1: Install dependencies & create directories"),
    code_cell(SETUP),

    md_cell("## Step 2: Write source files to Colab filesystem"),
    writefile_cell("env/__init__.py",           ""),
    writefile_cell("agent/__init__.py",         ""),
    writefile_cell("utils/__init__.py",         ""),
    writefile_cell("env/pacman_env.py",         read("env/pacman_env.py")),
    writefile_cell("utils/replay_buffer.py",    read("utils/replay_buffer.py")),
    writefile_cell("agent/dqn_agent.py",        read("agent/dqn_agent.py")),
    writefile_cell("train.py",                  read("train.py")),
    writefile_cell("plot_metrics.py",           read("plot_metrics.py")),

    md_cell("## Step 3: Train the agent (6 000 episodes)"),
    code_cell(RUN_TRAIN),

    md_cell("## Step 4: Visualise training curves"),
    code_cell(RUN_PLOT),

    md_cell("## Step 5: Download weights & plots"),
    code_cell(DOWNLOAD),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4",
                  "name": "pacman_rl_v5.ipynb"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": cells,
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'pacman_rl_colab.ipynb')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f'Notebook written -> {out}  ({len(cells)} cells)')
