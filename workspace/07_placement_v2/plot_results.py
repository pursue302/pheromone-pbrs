from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
root = Path(__file__).resolve().parents[2]
rows = json.loads((Path(__file__).parent / 'push/data/episode_rows.json').read_text())
def panel(name, labels, series, limit):
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    x = np.arange(len(labels))
    for j, (title, counts) in enumerate(series):
        bars = ax.bar(x + (j-(len(series)-1)/2)*0.36, counts, 0.34, label=title, color=['#256478','#d48644'][j])
        ax.bar_label(bars, padding=2)
    ax.set(xticks=x, xticklabels=labels, ylim=(0,limit*1.23), ylabel=f'Successes out of {limit}')
    ax.legend(frameon=False, loc='upper left', ncol=2)
    ax.spines[['right','top']].set_visible(False)
    fig.tight_layout()
    fig.savefig(root/'paper/figures'/f'{name}.pdf')
panel('v2_coverage',['Unshaped','Training','Planning','Both'],[('Full demonstrations',[25,6,46,34]),('First 40% removed',[25,10,48,27])],48)
panel('v2_friction',['Unshaped','Static','Dynamic','Adaptive','Fixed mix'],[('Reduced friction',[8,34,34,36,34])],36)
arms = ['actor','dist','phi']
panel('v2_push',['Noisy expert','Distance','Distance + potential'],[(label,[sum(r[key] for r in rows if r['arm']==arm) for arm in arms]) for key,label in [('ever_success','Reached during episode'),('final_success','Successful at end')]],20)
