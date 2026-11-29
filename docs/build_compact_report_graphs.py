"""Draw concise report graphs from verified saved predictions and fold scores.

No model fitting or model-directory writes occur here.
"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from build_professor_presentation import read_csv, verify_answers

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
SIM = ROOT / 'models/simulated-loads/runs/final-20261127'
TIM = ROOT / 'models/timestamped-loads/runs/timestamped'


def main():
    sim = json.loads((SIM / 'test_metrics.json').read_text())['test']
    tim = json.loads((TIM / 'test_metrics.json').read_text())['test']
    answers = read_csv(SIM / 'test_predictions.csv')
    for target in ('behaviour', 'circuit'):
        verify_answers(answers, target, 'predicted_' + target, sim[target])
    joint = sum(all(r[t] == r['predicted_' + t] for t in ('behaviour', 'circuit')) for r in answers)
    assert joint == sim['joint_correct']
    verify_answers(read_csv(TIM / 'test_predictions.csv'), 'actual_load', 'predicted_load', tim)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.titlesize': 13, 'axes.titleweight': 'bold',
                         'axes.spines.top': False, 'axes.spines.right': False})
    blue, teal, orange = '#234a70', '#287d88', '#b56b2a'
    rows = list(csv.DictReader((ROOT / 'models/simulated-loads/outputs/development-comparison/comparison.csv').open()))
    old = {r['configuration']: r for r in rows}
    selection = json.loads((SIM / 'selection.json').read_text())
    scores = [old['original_19'], selection['validation'], old['all_32']]
    fig, ax = plt.subplots(figsize=(8.4, 3.4), layout='constrained')
    x = np.arange(3)
    for offset, key, label, color in [(-.25, 'behaviour_accuracy', 'Behaviour', blue),
                                     (0, 'circuit_accuracy', 'Circuit', teal),
                                     (.25, 'joint_accuracy', 'Both correct', orange)]:
        bars = ax.bar(x + offset, [float(r[key]) * 100 for r in scores], width=.23,
                      label=label, color=color)
        ax.bar_label(bars, fmt='%.2f', fontsize=10, padding=3)
    ax.set(xticks=x, xticklabels=['Original 19', 'Final 26', 'Earlier 32'],
           ylabel='Validation accuracy (%)', ylim=(0, 111))
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.14), frameon=False, fontsize=11)
    ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.savefig(DOCS / 'feature_assignment_feature_effects.png', dpi=240, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.3, 7.7), layout='constrained')
    for ax, result, title in [(axes[0, 0], tim, 'A  Recording labels'),
                               (axes[0, 1], sim['behaviour'], 'B  Workbook behaviour'),
                               (axes[1, 0], sim['circuit'], 'C  Workbook circuit')]:
        matrix = np.asarray(result['confusion_matrix'])
        labels = result['labels']
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max())
        ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)),
               yticklabels=labels, xlabel='Predicted', ylabel='Actual', title=title)
        ax.tick_params(labelsize=11)
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, str(value), ha='center', va='center', fontsize=11,
                    color='white' if value > matrix.max() / 2 else '#17283d')
    ax = axes[1, 1]
    values = [tim['accuracy'], sim['behaviour']['accuracy'], sim['circuit']['accuracy'], sim['joint_accuracy']]
    labels = ['Recording', 'Behaviour', 'Circuit', 'Both targets']
    bars = ax.barh(labels[::-1], np.array(values[::-1]) * 100,
                   color=[orange, teal, teal, blue])
    for bar, value in zip(bars, values[::-1]):
        ax.text(3, bar.get_y() + bar.get_height()/2, f'{100*value:.2f}%',
                va='center', color='white', fontsize=12, weight='bold')
    ax.set(xlim=(0, 100), xlabel='Accuracy (%)', title='D  Saved evaluation scores')
    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    fig.savefig(DOCS / 'feature_assignment_results.png', dpi=240, facecolor='white')
    plt.close(fig)
    print('Verified all three matrices against saved predictions; wrote two report graph panels.')


if __name__ == '__main__':
    main()
