"""Build the released manuscript in a fresh directory under runs/."""
import json
import os
import re
import shutil
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent


def prepare_paper(out, redraw, run_logged):
    source = PAPER / 'main.tex'
    names = set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{figures/([^/{}]+\.pdf)\}',
                           source.read_text(encoding='utf-8')))
    if not names:
        raise RuntimeError('No figure inputs found in paper/main.tex')
    images = out / 'figures'
    images.mkdir(parents=True)
    shutil.copy2(source, out / 'main.tex')
    if redraw:
        run_logged([sys.executable, PAPER / 'revised_figures.py', '--out', images],
                   out / 'plot-log')
    else:
        for name in names:
            src = PAPER / 'figures' / name
            if not src.is_file():
                raise RuntimeError(f'Missing paper/figures/{name}. Restore it or use --redraw.')
            shutil.copy2(src, images / name)
    missing = names - {p.name for p in images.glob('*.pdf') if p.stat().st_size}
    if missing:
        raise RuntimeError('Missing generated figures: ' + ', '.join(sorted(missing)))


def figures(out, run_logged):
    prepare_paper(out, True, run_logged)
    print('Figures:', out / 'figures')


def report(out, dry_run, run_logged, redraw=False):
    tectonic = shutil.which(os.environ.get('CODEX_TECTONIC_PATH', 'tectonic'))
    xelatex = shutil.which('xelatex')
    if tectonic:
        command = [tectonic, '--untrusted', '--keep-logs', '--outdir', 'build']
        bundle = os.environ.get('TECTONIC_BUNDLE')
        if bundle:
            command.extend(['--only-cached', '--bundle', os.path.relpath(bundle, out)])
        command.append('main.tex')
    elif xelatex:
        command = [xelatex, '-no-shell-escape', '-interaction=nonstopmode',
                   '-halt-on-error', '-output-directory=build', 'main.tex']
    else:
        raise RuntimeError('Install Tectonic or XeLaTeX on PATH (see README.md).')
    if dry_run:
        print(json.dumps(dict(command=command, output=str(out), redraw=redraw), indent=2))
        return
    prepare_paper(out, redraw, run_logged)
    build = out / 'build'
    build.mkdir()
    for _ in range(1 if tectonic else 3):
        run_logged(command, out, cwd=out)
    pdf = build / 'main.pdf'
    if not pdf.is_file() or not pdf.stat().st_size:
        raise RuntimeError('Compiler produced no PDF')
    log = (build / 'main.log').read_text(encoding='utf-8', errors='replace')
    if 'There were undefined references' in log or 'There were undefined citations' in log:
        raise RuntimeError(f'Unresolved references. Inspect {build / "main.log"}')
    print('PDF:', pdf)
