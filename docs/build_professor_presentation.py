"""Build verified presentation charts and a PDF from saved model results.

Use --charts with the project's plotting environment, then --pdf with an
environment containing reportlab and pypdf. No model is trained or replaced.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SIM = ROOT / "models/simulated-loads/runs/final-20261127"
HISTORY = ROOT / "models/simulated-loads/outputs/development-comparison"
STUDY = ROOT / "models/simulated-loads/outputs/development-comparison"
TIM = ROOT / "models/timestamped-loads/runs/timestamped"
DATA = DOCS / "presentation_data.json"


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_answers(rows, target, predicted, result):
    labels = result["labels"]
    counts = Counter((row[target], row[predicted]) for row in rows)
    matrix = [[counts[a, b] for b in labels] for a in labels]
    check(matrix == result["confusion_matrix"], f"Confusion matrix mismatch: {target}")
    correct = sum(row[target] == row[predicted] for row in rows)
    check(correct == result["correct"], f"Correct-count mismatch: {target}")
    check(abs(correct / len(rows) - result["accuracy"]) < 1e-14, "Accuracy mismatch")
    f1s = []
    for i, label in enumerate(labels):
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        denominator = support + predicted_count
        f1 = 2 * matrix[i][i] / denominator if denominator else 0
        f1s.append(f1)
        check(abs(support - result["per_class"][label]["support"]) < 1e-14, "Support mismatch")
        check(abs(matrix[i][i] / support - result["per_class"][label]["recall"]) < 1e-14, "Recall mismatch")
    check(abs(sum(f1s) / len(f1s) - result["macro_f1"]) < 1e-14, "Macro-F1 mismatch")


def collect():
    sim, selection = read_json(SIM / "test_metrics.json"), read_json(SIM / "selection.json")
    tim = read_json(TIM / "test_metrics.json")
    answers = read_csv(SIM / "test_predictions.csv")
    for target in ("behaviour", "circuit"):
        verify_answers(answers, target, f"predicted_{target}", sim["test"][target])
    joint = sum(all(row[t] == row[f"predicted_{t}"] for t in ("behaviour", "circuit")) for row in answers)
    check(joint == sim["test"]["joint_correct"], "Joint count mismatch")
    check(abs(joint / len(answers) - sim["test"]["joint_accuracy"]) < 1e-14, "Joint accuracy mismatch")
    for condition, result in sim["by_condition"].items():
        subset = [row for row in answers if row["condition"] == condition]
        check(len(subset) == result["rows"], "Condition row mismatch")
        for target in ("behaviour", "circuit"):
            verify_answers(subset, target, f"predicted_{target}", result[target])
        correct = sum(all(row[t] == row[f"predicted_{t}"] for t in ("behaviour", "circuit")) for row in subset)
        check(abs(correct / len(subset) - result["joint_accuracy"]) < 1e-14, "Condition joint mismatch")
    verify_answers(read_csv(TIM / "test_predictions.csv"), "actual_load", "predicted_load", tim["test"])
    folds = [row for row in read_csv(SIM / "cv_folds.csv") if row["configuration"] == selection["configuration"]]
    check(len(folds) == 4, "Expected four selected validation folds")
    for metric, score in selection["validation"].items():
        check(abs(sum(float(row[metric]) for row in folds) / 4 - score) < 1e-14, "Validation mean mismatch")
    previous = {row["configuration"]: row for row in read_csv(STUDY / "comparison.csv")}
    data = {
        "workbook": sim, "selection": selection, "timestamped": tim,
        "workbook_audit": read_json(SIM / "audit.json"),
        "workbook_training": read_json(SIM / "training.json"),
        "selected_folds": folds,
        "feature_representations": [
            {"label": "Original inputs", "features": 19,
             **{key: float(previous["original_19"][key]) for key in selection["validation"]}},
            {"label": "Final compact", "features": 26, **selection["validation"]},
            {"label": "Earlier full set", "features": 32,
             **{key: float(previous["all_32"][key]) for key in selection["validation"]}},
        ],
        "initial_workbook_comparison": read_csv(HISTORY / "initial-classifier-comparison.csv"),
        "compact_comparison": read_csv(SIM / "comparison.csv"),
        "timestamped_comparison": read_csv(TIM / "comparison.csv"),
        "verification": {"independent_prediction_recounts_match": True,
                         "validation_means_recount_match": True,
                         "condition_scores_recount_match": True,
                         "existing_model_tests_passed": {"timestamped": 20, "simulated": 12},
                         "no_training_performed_for_charts": True},
    }
    DATA.write_text(json.dumps(data, indent=2) + "\n")
    return data


def charts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    import numpy as np

    data = collect()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    blue, teal, orange, ink = "#3159A7", "#087F80", "#C36C23", "#17283D"

    def finish(fig, path):
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    def grouped(ax, labels, series, ylabel="Accuracy (%)"):
        positions = np.arange(len(labels))
        width = .75 / len(series)
        for i, (name, values, color) in enumerate(series):
            bars = ax.bar(positions + (i - (len(series) - 1) / 2) * width,
                          np.asarray(values) * 100, width=width * .94, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set(xticks=positions, xticklabels=labels, ylim=(0, 108), ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.16)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=len(series), frameon=False)

    validation, holdout = data["selection"]["validation"], data["workbook"]["test"]
    fig, ax = plt.subplots(figsize=(11.8, 4.6), layout="constrained")
    grouped(ax, ["Behaviour", "Circuit", "Both correct"], [
        ("Development validation", [validation["behaviour_accuracy"], validation["circuit_accuracy"], validation["joint_accuracy"]], blue),
        ("Previously examined holdout", [holdout["behaviour"]["accuracy"], holdout["circuit"]["accuracy"], holdout["joint_accuracy"]], teal)])
    ax.set_title("Final workbook model: separate evaluation results", pad=16)
    finish(fig, SIM / "presentation_results.png")

    representations = data["feature_representations"]
    fig, ax = plt.subplots(figsize=(11.8, 4.7), layout="constrained")
    grouped(ax, [f"{row['label']}\n{row['features']} features" for row in representations], [
        ("Behaviour", [r["behaviour_accuracy"] for r in representations], blue),
        ("Circuit", [r["circuit_accuracy"] for r in representations], teal),
        ("Both correct", [r["joint_accuracy"] for r in representations], orange)])
    ax.set_title("Feature representation: same gradient boosting settings and development folds", pad=16)
    finish(fig, SIM / "presentation_feature_effects.png")

    def confusion(ax, result, title):
        matrix, labels = np.asarray(result["confusion_matrix"]), result["labels"]
        ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)),
               yticklabels=labels, xlabel="Predicted label", ylabel="Actual label", title=title)
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, str(value), ha="center", va="center", fontsize=10,
                    color="white" if value > matrix.max() / 2 else ink)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    for ax, target in zip(axes, ("behaviour", "circuit")):
        confusion(ax, holdout[target], target.capitalize())
    finish(fig, SIM / "presentation_confusion_matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained", gridspec_kw={"width_ratios": [1, 2]})
    for ax, target, color in zip(axes, ("behaviour", "circuit"), (blue, teal)):
        result = holdout[target]
        values = [result["per_class"][label]["recall"] * 100 for label in result["labels"]]
        bars = ax.bar(result["labels"], values, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set(ylim=(0, 110), ylabel="Recall (%)", title=f"{target.capitalize()}: fraction of each actual class recovered")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.16)
    finish(fig, SIM / "presentation_class_recall.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained")
    conditions = data["workbook"]["by_condition"]
    names = ["normal", "tough"]
    grouped(axes[0], [f"{n.capitalize()}\nn={conditions[n]['rows']:,}" for n in names], [
        ("Behaviour", [conditions[n]["behaviour"]["accuracy"] for n in names], blue),
        ("Circuit", [conditions[n]["circuit"]["accuracy"] for n in names], teal),
        ("Both", [conditions[n]["joint_accuracy"] for n in names], orange)])
    axes[0].set_title("Previously examined holdout: conditions")
    folds = data["selected_folds"]
    bars = axes[1].bar([f"Fold {int(r['fold']) + 1}" for r in folds],
                       [100 * float(r["joint_accuracy"]) for r in folds], color=blue)
    axes[1].bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
    axes[1].set(ylim=(0, 108), ylabel="Both-label accuracy (%)", title="Development: expanding-date validation")
    axes[1].set_axisbelow(True)
    axes[1].grid(axis="y", alpha=.16)
    finish(fig, SIM / "presentation_conditions_and_folds.png")

    def ranking(ax, names, values, colors, title):
        positions = np.arange(len(names))
        bars = ax.barh(positions, values, color=colors, height=.62)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
        ax.set(yticks=positions, yticklabels=names, xlim=(0, 1.1), xlabel="Mean validation macro-F1", title=title)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.15)

    labels = {"majority": "Majority baseline (32)", "extra_trees_raw": "Extra Trees (19)",
              "extra_trees_response": "Extra Trees (32)", "random_forest_response": "Random forest (32)",
              "boosting_response": "Gradient boosting (32)", "boosting_response_deep": "Deeper boosting (32)"}
    rows = data["initial_workbook_comparison"]
    fig, ax = plt.subplots(figsize=(11.8, 4.5), layout="constrained")
    ranking(ax, [labels[r["model"]] for r in rows], [float(r["mean_macro_f1"]) for r in rows],
            [teal if r["model"] == "boosting_response" else blue for r in rows],
            "Initial workbook pipeline comparison (feature counts in parentheses)")
    finish(fig, SIM / "presentation_classifier_selection.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    result = data["timestamped"]["test"]
    confusion(axes[0], result, "Recording label confusion matrix")
    values = [result["per_class"][label]["recall"] * 100 for label in result["labels"]]
    bars = axes[1].bar(result["labels"], values, color=teal)
    axes[1].bar_label(bars, fmt="%.1f", padding=4)
    axes[1].set(ylim=(0, 110), ylabel="Recall (%)", title="Recall for each actual recording class")
    axes[1].set_axisbelow(True)
    axes[1].grid(axis="y", alpha=.16)
    finish(fig, TIM / "presentation_results.png")

    rows = data["timestamped_comparison"]
    fig, ax = plt.subplots(figsize=(11.8, 5.3), layout="constrained")
    ranking(ax, [r["model"].replace("_", " ") for r in rows], [float(r["macro_f1_mean"]) for r in rows],
            [teal if r["model"] == "extra_trees_half" else blue for r in rows],
            "Timestamped recordings: house-grouped development comparison")
    finish(fig, TIM / "presentation_classifier_selection.png")

    def architecture(path, timestamped=False):
        fig, ax = plt.subplots(figsize=(11.8, 2.4), layout="constrained")
        ax.set(xlim=(0, 12), ylim=(0, 4))
        ax.axis("off")

        def box(x, y, w, h, text, fill="#EDF3FA"):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.06,rounding_size=.08",
                                       facecolor=fill, edgecolor="#B9C7D7", linewidth=1.1))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=ink, fontsize=11)

        def arrow(start, end):
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color="#5C6D80", linewidth=1.4))

        if timestamped:
            texts = ["Complete recording\n23 channels", "8 summaries each\n184 features", "Median imputation\n+ 64 missing flags", "400 Extra Trees\n248 inputs", "R / I / RC / RLC\n+ probabilities"]
            for i, text in enumerate(texts):
                x = .1 + i * 2.4
                box(x, 1.4, 2.12, 1.05, text, "#EAF4F1" if i == 4 else "#EDF3FA")
                if i:
                    arrow((x - .26, 1.925), (x - .04, 1.925))
        else:
            box(.1, 1.45, 2.0, 1.05, "19 original\nelectrical inputs")
            box(2.55, 1.45, 2.05, 1.05, "Calculate and retain\n7 added features")
            box(5.05, 1.45, 2.0, 1.05, "26 features\nMedian imputation")
            box(7.7, 2.45, 2.25, .95, "Behaviour boosting\n3 classes", "#EAF4F1")
            box(7.7, .55, 2.25, .95, "Circuit boosting\n7 classes", "#EAF4F1")
            ax.text(11, 2.92, "CC / CP / CZ", ha="center", va="center", fontsize=10, color=ink)
            ax.text(11, 1.02, "R / L / C / RL\nRC / LC / RLC", ha="center", va="center", fontsize=10, color=ink)
            for a, b in [((2.18, 1.97), (2.49, 1.97)), ((4.68, 1.97), (4.99, 1.97)),
                         ((7.12, 2.05), (7.64, 2.92)), ((7.12, 1.85), (7.64, 1.02)),
                         ((10.02, 2.92), (10.35, 2.92)), ((10.02, 1.02), (10.35, 1.02))]:
                arrow(a, b)
        finish(fig, path)

    architecture(SIM / "presentation_architecture.png")
    architecture(TIM / "presentation_architecture.png", timestamped=True)
    print("Created 10 presentation charts; independent prediction recounts passed.")


def pdf():
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import Paragraph, Table, TableStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from pypdf import PdfReader

    data = read_json(DATA)
    out = DOCS / "professor-presentation.pdf"
    width, height, margin = 960, 540, 42
    ink, blue, teal = colors.HexColor("#17283D"), colors.HexColor("#3159A7"), colors.HexColor("#087F80")
    muted = colors.HexColor("#52647A")
    canvas = Canvas(str(out), pagesize=(width, height))
    canvas.setTitle("Electrical load classification - professor presentation")
    canvas.setAuthor("")
    regular, bold = "Helvetica", "Helvetica-Bold"
    pairs = [
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
    ]
    for normal_path, bold_path in pairs:
        if Path(normal_path).is_file() and Path(bold_path).is_file():
            regular, bold = "Presentation", "Presentation-Bold"
            pdfmetrics.registerFont(TTFont(regular, normal_path))
            pdfmetrics.registerFont(TTFont(bold, bold_path))
            pdfmetrics.registerFontFamily(regular, normal=regular, bold=bold, italic=regular, boldItalic=bold)
            break
    body_style = ParagraphStyle("body", fontName=regular, fontSize=12, leading=17, textColor=ink)
    small_style = ParagraphStyle("small", parent=body_style, fontSize=10, leading=14)
    title_style = ParagraphStyle("title", parent=body_style, fontName=bold, fontSize=25, leading=29)
    page = 0

    def paragraph(text, x, y, w, style=body_style):
        item = Paragraph(text, style)
        _, h = item.wrap(w, 1000)
        item.drawOn(canvas, x, y - h)
        check(y - h >= 37, f"Text outside page on page {page}")
        return y - h

    def start(title, subtitle):
        nonlocal page
        if page:
            canvas.showPage()
        page += 1
        canvas.setFillColor(blue)
        canvas.rect(margin, height - 32, 32, 3, fill=1, stroke=0)
        paragraph(title, margin, height - 49, width - 2 * margin, title_style)
        paragraph(subtitle, margin, height - 85, width - 2 * margin, small_style)
        canvas.setStrokeColor(colors.HexColor("#DFE6EE"))
        canvas.line(margin, 31, width - margin, 31)
        canvas.setFont(regular, 8)
        canvas.setFillColor(muted)
        canvas.drawString(margin, 18, "CTEE | Supplied datasets | 27 November 2026")
        canvas.drawRightString(width - margin, 18, f"{page:02d}")

    def picture(path, x, y, w, h):
        image = ImageReader(str(path))
        iw, ih = image.getSize()
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        canvas.drawImage(image, x + (w - dw) / 2, y + (h - dh) / 2, dw, dh, mask="auto")

    def table(rows, x, top, widths, font_size=11):
        style = ParagraphStyle("cell", parent=body_style, fontSize=font_size, leading=font_size + 4)
        header = ParagraphStyle("header", parent=style, fontName=bold, textColor=colors.white)
        contents = [[Paragraph(str(value), header if r == 0 else style) for value in row]
                    for r, row in enumerate(rows)]
        item = Table(contents, colWidths=widths, hAlign="LEFT")
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), blue), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F3F6FA"), colors.white]),
            ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor("#DFE6EE")),
        ]))
        _, h = item.wrap(sum(widths), height)
        check(top - h >= 37, f"Table outside page on page {page}")
        item.drawOn(canvas, x, top - h)
        return top - h

    start("Electrical load classification", "Two independent models in one local repository. Start here, then demonstrate live inference.")
    table([
        ["Model", "Classifier and task", "What to show"],
        ["Workbook model<br/>Final version", "Two Histogram Gradient Boosting estimators<br/>Behaviour + circuit; 19 original + 7 added features", "Pages 2-8<br/>26 features; two output labels"],
        ["Timestamped model", "400 Extra Trees<br/>One R/I/RC/RLC label per complete recording", "Page 9<br/>184 summaries; 248 fitted inputs"],
    ], margin, 403, [172, 435, 269], 12)
    paragraph("<b>Presentation order:</b> explain the task and architecture, show the feature experiment, inspect errors, then run the saved model live. Commands and source-file pointers are on page 10.", margin, 213, 876)
    paragraph("<b>Scope:</b> the workbook describes simulated electrical loads. Its final holdout was previously examined. The timestamped task uses supplied recording features and annotations. These datasets/tasks differ, so raw accuracy numbers do not rank the classifiers against one another.", margin, 137, 876)
    paragraph("The main presentation file is docs/professor-presentation.pdf. The detailed file map and rehearsal steps are in docs/professor-demo.md.", margin, 67, 876, small_style)

    start("Workbook model: architecture and retained features", "One load requires its complete four-level voltage sweep. Seven derived features reuse the supplied measurements.")
    picture(SIM / "presentation_architecture.png", margin, 264, 876, 165)
    table([
        ["Retained additions", "Count", "Interpretation"],
        ["Current and power voltage exponents", "2", "How strongly current/power change with voltage; fitted using all four voltage levels"],
        ["Current and power ratios at about 90% voltage", "2", "Low-voltage measurement divided by the normal-voltage measurement"],
        ["Current and power ratios at about 105% voltage", "2", "High-voltage measurement divided by the normal-voltage measurement"],
        ["Current-to-voltage harmonic distortion ratio", "1", "Relative distortion in the current waveform"],
    ], margin, 259, [350, 62, 464], 11)
    paragraph("Each estimator uses 250 boosting rounds, up to 15 leaves per tree, learning rate 0.07 and L2=1. Small trees improve class scores sequentially; histogram bins make split searches efficient.", margin, 71, 876, small_style)

    start("Workbook model: final evaluation results", "Development validation guided selection. The later-date holdout is a descriptive re-evaluation, not a fresh independent test.")
    picture(SIM / "presentation_results.png", margin, 126, 876, 302)
    paragraph("<b>Development:</b> trained on 13,300 rows; four expanding-date validation folds. Mean joint accuracy is <b>96.98%</b>; mean target macro-F1 is <b>0.9847</b>.", margin, 111, 876)
    paragraph("<b>Reused holdout:</b> both labels correct on <b>3,401 / 3,500</b> loads (97.17%). Behaviour: 3,473 correct; circuit: 3,428 correct. These rows were excluded from fitting.", margin, 67, 876, small_style)

    start("Feature experiment: what the seven additions changed", "Controlled representation comparison: same gradient boosting settings and same four development folds.")
    picture(SIM / "presentation_feature_effects.png", margin, 132, 876, 296)
    paragraph("Joint validation accuracy increased from <b>89.73% to 96.98%</b>: an observed gain of <b>7.25 percentage points</b>. The compact model retains seven additions, reduced from thirteen.", margin, 116, 876)
    paragraph("Features can interact, so single-feature gains cannot be added together. The compact/full-set difference is small and has not been established as statistically significant.", margin, 66, 876, small_style)

    start("Workbook model: inspect the mistakes", "Previously examined holdout, n=3,500. Rows are actual labels; columns are predictions. Diagonal entries are correct.")
    picture(SIM / "presentation_confusion_matrices.png", margin, 117, 876, 312)
    paragraph("<b>27 behaviour errors; 72 circuit errors; 99 rows with at least one incorrect label.</b> The largest circuit confusion is 38 actual RLC loads classified as RC.", margin, 101, 876)
    paragraph("RLC recall is <b>90.48%</b>, below its overall circuit accuracy. Per-class errors remain useful evidence even when headline accuracy is high.", margin, 61, 876, small_style)

    start("Workbook model: per-class recall", "Previously examined holdout. Recall means the fraction of actual examples of a class that were recovered correctly.")
    picture(SIM / "presentation_class_recall.png", margin, 124, 876, 302)
    paragraph("Balanced class counts support evaluation, but difficult circuit classes remain. RLC has the lowest recall; RC precision is also affected by the RLC-to-RC errors.", margin, 105, 876)
    paragraph("The model predicts the supplied simulated labels. Agreement does not independently verify the physical circuit of an arbitrary real appliance.", margin, 65, 876, small_style)

    start("Workbook model: conditions and validation consistency", "The panels use separate evaluation sets. Normal/tough labels are audit metadata and never classifier inputs.")
    picture(SIM / "presentation_conditions_and_folds.png", margin, 124, 876, 303)
    paragraph("Joint reused-holdout accuracy: <b>97.80% normal</b> (1,729 rows), <b>96.56% tough</b> (1,771 rows). Development folds always train on earlier dates and validate on later dates.", margin, 108, 876)
    paragraph("Training fit is 100%. Repeated development comparisons and reuse of a holdout limit the strength of generalization claims. Real measured appliance performance has not been established.", margin, 67, 876, small_style)

    start("Why gradient boosting was selected for the workbook", "Development comparison of the original six pipeline settings. Parentheses indicate feature counts.")
    picture(SIM / "presentation_classifier_selection.png", margin, 127, 876, 300)
    paragraph("Boosting had the highest mean target macro-F1 among the tested initial pipelines. The feature count varies for the raw Extra Trees control, so this compares complete pipelines.", margin, 111, 876)
    paragraph("Then eight six/seven-addition candidates used the fixed boosting settings. The chosen seven-feature set narrowly exceeded the strongest six-feature set. It is the best observed candidate, not a proven global optimum.", margin, 65, 876, small_style)

    start("Timestamped model: a separate recording task", "400 Extra Trees. One prediction per complete recording; 215 recordings from held-out houses in the saved evaluation.")
    paragraph("23 measured channels produce 184 summaries. Imputation adds 64 missing-value flags, giving 248 fitted inputs.", margin, 426, 876, small_style)
    picture(TIM / "presentation_results.png", margin, 124, 876, 278)
    paragraph("<b>Accuracy 93.95% (202/215); macro-F1 0.9275.</b> All 13 errors are false RLC predictions: ten actual I and three actual R recordings. Preserve the supplied label I exactly.", margin, 110, 876, small_style)
    paragraph("The house-held-out evaluation was repeated after a duplicate-group correction. The input contains supplied precomputed features; physical circuit labels have not been independently verified.", margin, 68, 876, small_style)

    start("Live demonstration and the code to open", "Run these commands from the existing local CTEE repository. Present saved results separately from live usage examples.")
    table([
        ["Command", "What the professor sees"],
        ["python run_model.py list", "The three dataset projects and classifier names"],
        ["python run_model.py simulated demo", "Saved result verification + live predictions for five unlabelled development examples"],
        ["python run_model.py timestamped demo", "Saved result verification + live predictions for four complete development recordings"],
        ["python run_model.py simulated verify --refit", "Optional fixed-seed training reproduction without replacing saved weights"],
    ], margin, 414, [400, 476], 11)
    paragraph("<b>Code order for the workbook model</b> (under models/simulated-loads/workbook_classifier/):", margin, 230, 876)
    paragraph("<b>data.py</b>: workbook checks and splits. <b>features.py</b>: feature formulas and retained columns. <b>experiment.py</b>: classifier settings, metrics and prediction. <b>compact.py</b>: compact selection and training. <b>__main__.py</b>: command-line interface.", margin, 201, 876)
    paragraph("<b>Defence:</b> We used physically meaningful voltage-response features, compared them with a fixed-classifier baseline, and verified the saved predictions. The high score is consistent with the simulation's structure. We disclose training fit, the reused holdout and untested real-appliance performance. Reproducibility supports implementation consistency; it does not establish universal accuracy.", margin, 128, 876)
    paragraph("Use docs/professor-demo.md for the complete file-by-file map. All 32 model tests previously passed; the chart builder independently recounted the saved predictions before drawing these figures.", margin, 66, 876, small_style)

    canvas.save()
    reader = PdfReader(str(out))
    check(len(reader.pages) == 10, "Unexpected page count")
    for i, sheet in enumerate(reader.pages, start=1):
        check(len(sheet.extract_text()) > 150, f"Page {i} has insufficient extractable text")
    data["verification"]["pdf_pages"] = len(reader.pages)
    data["verification"]["pdf_text_checks_passed"] = True
    data["verification"]["presentation_fonts_embedded"] = regular == "Presentation"
    DATA.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Created {out}, {len(reader.pages)} pages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charts", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    if not args.charts and not args.pdf:
        parser.error("Choose --charts or --pdf")
    if args.charts:
        charts()
    if args.pdf:
        pdf()


if __name__ == "__main__":
    main()
