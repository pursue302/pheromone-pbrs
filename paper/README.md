# Pheromone Potentials for Learning and Planning

[Read the eight-page paper](main.pdf) · [LaTeX source](main.tex)

The paper compares trajectory representations, training-time shaping and planning-time guidance. Its ten external figures are included in [figures/](figures/). The tables and bibliography are embedded in the source.

## Compile from the repository root

Use Python 3.11 or 3.12 and either Tectonic or XeLaTeX on your PATH. No Python packages or simulator are required for this step. On Ubuntu or WSL Ubuntu, you can install XeLaTeX with:

```bash
sudo apt-get update
sudo apt-get install -y python3 texlive-xetex texlive-latex-extra lmodern
python3 run.py report --out paper-check
```

If you already have Tectonic or XeLaTeX installed, use `python run.py report --out paper-check`. The runner prefers Tectonic, which normally downloads TeX resources on first use. An existing local bundle ZIP can be supplied through `TECTONIC_BUNDLE`.

Open `runs/paper-check/build/main.pdf`. The runner leaves the published PDF intact. Omit `--out` on subsequent runs for a fresh output directory. For a direct Tectonic build that replaces the local PDF, run `cd paper` and then `tectonic main.tex`.

## Regenerate figures from saved results

From the repository root with the same TeX installation:

```bash
python -m pip install -r paper/requirements.txt
python run.py report --redraw --out redrawn
```

Look in `runs/redrawn/figures/` and `runs/redrawn/build/main.pdf`. For graphics alone, run `python run.py figures`. The [plotting script](revised_figures.py) reads [paper_data.json](paper_data.json), three screenshots, [PointMaze seed records](../workspace/05_pointmaze_medium/results/) and [AntMaze traces](../workspace/06_antmaze/data/paths.json). Several panels use published counts embedded in the script. Redrawing does not rerun training.

The historical audit and packaging scripts describe an earlier evidence archive. The current build uses [build.py](build.py).
