"""Run the Excel, Drive and ZIP projects with their isolated model environments."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {
    "timestamped": {
        "folder": "timestamped-loads", "module": "load_classifier",
        "classifier": "Extra Trees, 400 trees",
        "task": "One R/I/RC/RLC label per complete recording",
        "run": "runs/timestamped", "example": "examples/recordings.csv",
        "plot": "runs/timestamped/test_results.png",
        "verify": ["verify"],
    },
    "simulated": {
        "folder": "simulated-loads", "module": "workbook_classifier",
        "classifier": "Two Histogram Gradient Boosting classifiers",
        "task": "Behaviour CC/CP/CZ and seven circuit labels per simulated load",
        "run": "runs/final-20261127", "example": "examples/loads.csv",
        "plot": "runs/final-20261127/confusion_matrices.png",
        "verify": ["verify-final", "--read-only"],
    },
    "zip": {
        "folder": "model3_khusboo/forecasting", "module": "verify_forecasts",
        "classifier": "Hourly gradient boosting and monthly ridge regression",
        "task": "Forecast building demand and flag high-demand hours",
        "run": "results", "plot": "outputs/peak_confusion_matrix.png",
        "verify": ["--read-only"],
    },
}


def model_directory(name):
    return ROOT / "models" / MODELS[name]["folder"]


def python_for(directory):
    """Prefer an isolated model environment, otherwise use the invoking Python."""
    paths = [directory / ".venv/bin/python", directory / ".venv/Scripts/python.exe"]
    if directory.name == "forecasting":
        paths.extend([directory.parent / ".venv/bin/python", directory.parent / ".venv/Scripts/python.exe"])
    for path in paths:
        if path.is_file():
            return str(path)
    return sys.executable


def run(name, arguments, *, pytest=False, module=None):
    directory = model_directory(name)
    module = module or ("pytest" if pytest else MODELS[name]["module"])
    command = [python_for(directory), "-m", module, *map(str, arguments)]
    cache = directory / ".cache/matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", str(cache))
    environment.setdefault("LOKY_MAX_CPU_COUNT", "4")
    print(f"[{name}] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=directory, env=environment, check=True)


def read_json(path):
    return json.loads(path.read_text())


def info(name):
    specification = MODELS[name]
    directory = model_directory(name)
    artifacts = directory / specification["run"]
    if name == "zip":
        print(f"\nZIP: {specification['classifier']}")
        print(f"Task: {specification['task']}")
        for task in ("hourly", "monthly"):
            metrics = read_json(artifacts / f"{task}_test_metrics.json")
            score = metrics["overall"]
            print(f"{task.capitalize()} 2017 evaluation: MAE {score['mae_kw']:.3f} kW, WAPE {score['wape']:.2%}")
        print("Scope: forecasting, not circuit/behaviour classification. The 2017 data had previously been inspected.")
        print(f"Saved models: {(directory / 'artifacts').relative_to(ROOT)}")
        print(f"Report: {(directory / 'outputs/report.md').relative_to(ROOT)}", flush=True)
        return
    metrics = read_json(artifacts / "test_metrics.json")
    print(f"\n{name.upper()}: {specification['classifier']}", flush=True)
    print(f"Task: {specification['task']}")
    if name == "timestamped":
        score = metrics["test"]
        print("Inputs: 23 measured channels -> 184 recording summaries -> 248 fitted inputs including missing-value flags")
        print(f"Saved house-held-out evaluation: {score['accuracy']:.2%} accuracy, macro-F1 {score['macro_f1']:.4f}")
        print(f"Correct: {score['correct']}/{score['recordings']} recordings")
        print("History: the held-out-house evaluation was repeated after a duplicate-group correction.")
    else:
        selection = read_json(artifacts / "selection.json")
        validation = selection["validation"]
        score = metrics["test"]
        print(f"Inputs: 19 original + {selection['added_feature_count']} calculated = {selection['feature_count']} classifier features")
        print(f"Mean development validation: behaviour {validation['behaviour_accuracy']:.2%}, "
              f"circuit {validation['circuit_accuracy']:.2%}, both correct {validation['joint_accuracy']:.2%}")
        print(f"Previously examined holdout, descriptive re-evaluation: behaviour {score['behaviour']['accuracy']:.2%}, "
              f"circuit {score['circuit']['accuracy']:.2%}, both correct {score['joint_accuracy']:.2%}")
        print(f"Both correct: {score['joint_correct']}/{score['rows']} loads")
        print("Scope: simulated measurements and labels; real-appliance performance has not been established.")
    print(f"Trained model: {(artifacts / 'model.joblib').relative_to(ROOT)}")
    print(f"Report: {(artifacts / 'report.md').relative_to(ROOT)}")
    print(f"Results figure: {(directory / specification['plot']).relative_to(ROOT)}", flush=True)


def verify(name, refit=False):
    arguments = list(MODELS[name]["verify"])
    if refit:
        if name != "simulated":
            raise ValueError("--refit is supported for the simulated model; timestamped verify is a read-only replay")
        arguments.append("--refit")
    run(name, arguments)


def demo(name):
    if name == "zip":
        info(name)
        verify(name)
        directory = model_directory(name)
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        for task in ("hourly", "monthly"):
            output = directory / "outputs/demo" / f"{task}-{stamp}.csv"
            run(name, ["--history", directory / "results/hourly_measurements.csv.gz",
                       "--origin", "2018-01-01", "--task", task, "--output", output],
                module="predict_forecasts")
        print("Replayed forecasts from the dataset endpoint, January 2018. These are not current-date forecasts.")
        return
    info(name)
    print("\nChecking saved predictions and metrics before the demonstration...", flush=True)
    verify(name)
    directory = model_directory(name)
    output = directory / "outputs/demo" / f"predictions-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    run(name, ["predict", "--input", directory / MODELS[name]["example"], "--output", output])
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = (["id", "predicted_load"] if name == "timestamped"
               else ["sample_id", "predicted_behaviour", "predicted_circuit"])
    print("\nLive inference on unlabelled DEVELOPMENT examples (a usage demonstration):")
    widths = [max(len(column), *[len(row[column]) for row in rows[:5]]) for column in columns]
    print(" | ".join(column.ljust(width) for column, width in zip(columns, widths)))
    for row in rows[:5]:
        print(" | ".join(row[column].ljust(width) for column, width in zip(columns, widths)))
    print(f"Predicted {len(rows)} examples. Full probabilities: {output.relative_to(ROOT)}", flush=True)


def reproduce(name, destination):
    if name == "zip":
        raise ValueError("ZIP reproduction requires the original archive; follow models/model3_khusboo/README.md")
    directory = model_directory(name)
    target = (directory / destination).resolve()
    if not target.is_relative_to((directory / "runs").resolve()):
        raise ValueError("Reproduction output must be inside this model's runs/ folder")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Reproduction output must be a new, empty directory")
    if name == "timestamped":
        for action in ("compare", "train", "evaluate", "verify"):
            run(name, [action, "--run", target])
    else:
        run(name, ["finalize", "--run", target])
        run(name, ["verify-final", "--run", target, "--refit", "--read-only"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="model", required=True)
    commands.add_parser("list", help="List the three active dataset projects")
    for name in (*MODELS, "all"):
        command = commands.add_parser(name)
        actions = ["info", "verify", "demo", "test"]
        if name not in ("all", "zip"):
            actions.extend(["predict", "reproduce"])
        command.add_argument("action", choices=actions)
        command.add_argument("--input", type=Path)
        command.add_argument("--output", type=Path)
        command.add_argument("--run", type=Path)
        command.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if args.model == "list":
        for name, specification in MODELS.items():
            print(f"{name:12} models/{specification['folder']}/ | {specification['classifier']}")
        return
    if args.refit and (args.model != "simulated" or args.action != "verify"):
        parser.error("Use --refit with simulated verify")
    if args.action == "predict" and (args.input is None or args.output is None):
        parser.error("predict requires --input and --output, relative to your current directory")
    if args.action == "reproduce" and args.run is None:
        parser.error("reproduce requires --run runs/<new-name>, relative to the model folder")
    names = list(MODELS) if args.model == "all" else [args.model]
    try:
        for name in names:
            if args.action == "info":
                info(name)
            elif args.action == "verify":
                verify(name, args.refit)
            elif args.action == "demo":
                demo(name)
            elif args.action == "test":
                if name == "zip":
                    run(name, ["discover", "-s", ".", "-p", "test_forecasts.py", "-v"], module="unittest")
                else:
                    run(name, ["-q"], pytest=True)
            elif args.action == "predict":
                source, output = args.input.resolve(), args.output.resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"Missing input CSV: {source}")
                if output.exists() or output == source:
                    raise FileExistsError("Prediction output must be a new file")
                output.parent.mkdir(parents=True, exist_ok=True)
                run(name, ["predict", "--input", source, "--output", output])
            else:
                reproduce(name, args.run)
    except (ValueError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
