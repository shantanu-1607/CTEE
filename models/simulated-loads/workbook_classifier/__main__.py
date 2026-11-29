import argparse
import json
from pathlib import Path

from .experiment import evaluate, predict_csv, train, verify


def main():
    parser = argparse.ArgumentParser(description="Train and use the two-target simulated load model")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--source", type=Path, default=Path("data/workbook/source.xlsx"))
        command.add_argument("--run", type=Path, default=Path("runs/workbook-20261127"))
        if name == "verify":
            command.add_argument("--refit", action="store_true")
    for name in ("finalize", "verify-final"):
        command = commands.add_parser(name)
        command.add_argument("--source", type=Path, default=Path("data/workbook/source.xlsx"))
        command.add_argument("--run", type=Path, default=Path("runs/final-20261127"))
        if name == "finalize":
            command.add_argument("--original", type=Path, default=Path("runs/workbook-20261127"))
        else:
            command.add_argument("--refit", action="store_true")
            command.add_argument("--read-only", action="store_true", help="Check without rewriting verification.json")
    command = commands.add_parser("predict")
    command.add_argument("--model", type=Path, default=Path("runs/final-20261127/model.joblib"))
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "finalize":
            from .compact import finalize
            print(json.dumps(finalize(args.source, args.original, args.run), indent=2))
        elif args.command == "verify-final":
            from .compact import verify_final
            print(json.dumps(verify_final(args.source, args.run, args.refit, write_record=not args.read_only), indent=2))
        elif args.command == "train":
            print(json.dumps(train(args.source, args.run), indent=2))
        elif args.command == "evaluate":
            evaluate(args.source, args.run)
        elif args.command == "verify":
            print(json.dumps(verify(args.source, args.run, args.refit), indent=2))
        else:
            result = predict_csv(args.model, args.input, args.output)
            print(f"Wrote {len(result)} predictions to {args.output}")
    except (ValueError, FileNotFoundError, FileExistsError, AssertionError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
