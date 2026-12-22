"""Command line interface.

Examples (run from the project root):
    python -m src.cli train
    python -m src.cli predict --age 55 --sex male \
        --chest-pain-type asymptomatic --resting-bp 140 \
        --cholesterol 260 --fasting-blood-sugar 0 \
        --max-heart-rate 145 --exercise-angina 1 \
        --oldpeak 1.5 --num-vessels 1
"""

import argparse
import sys
from pathlib import Path

from src.data import generate_dataset
from src.model import load_model, predict_risk, save_model, train_models

DEFAULT_MODEL_PATH = Path("models/best_model.joblib")


def _add_train_parser(subparsers):
    parser = subparsers.add_parser("train", help="Train and compare the models")
    parser.add_argument("--n-samples", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument(
        "--save-data",
        default=None,
        help="Optional path to also save the synthetic dataset as CSV",
    )


def _add_predict_parser(subparsers):
    parser = subparsers.add_parser("predict", help="Predict risk for one person")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--sex", choices=["female", "male"], required=True)
    parser.add_argument(
        "--chest-pain-type",
        choices=["typical", "atypical", "non-anginal", "asymptomatic"],
        required=True,
    )
    parser.add_argument("--resting-bp", type=int, required=True)
    parser.add_argument("--cholesterol", type=int, required=True)
    parser.add_argument(
        "--fasting-blood-sugar", type=int, choices=[0, 1], required=True
    )
    parser.add_argument("--max-heart-rate", type=int, required=True)
    parser.add_argument("--exercise-angina", type=int, choices=[0, 1], required=True)
    parser.add_argument("--oldpeak", type=float, required=True)
    parser.add_argument("--num-vessels", type=int, choices=[0, 1, 2, 3], required=True)


def run_train(args):
    df = generate_dataset(n_samples=args.n_samples, seed=args.seed)
    if args.save_data:
        data_path = Path(args.save_data)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"Synthetic dataset saved to {data_path} ({len(df)} rows)")

    results, best_name, best_pipeline = train_models(df=df, seed=args.seed)

    print("\nTest-set results (synthetic data):")
    header = f"{'model':<22} {'accuracy':>8} {'precision':>9} {'recall':>7} {'f1':>6} {'roc_auc':>8}"
    print(header)
    print("-" * len(header))
    for name, metrics in results.items():
        print(
            f"{name:<22} {metrics['accuracy']:>8.3f} {metrics['precision']:>9.3f} "
            f"{metrics['recall']:>7.3f} {metrics['f1']:>6.3f} {metrics['roc_auc']:>8.3f}"
        )

    saved_to = save_model(best_pipeline, best_name, results[best_name], args.output)
    print(f"\nBest model by ROC-AUC: {best_name}")
    print(f"Saved to {saved_to}")
    return 0


def run_predict(args):
    if not Path(args.model).exists():
        print(
            f"No trained model found at {args.model}. "
            "Run `python -m src.cli train` first.",
            file=sys.stderr,
        )
        return 1

    bundle = load_model(args.model)
    features = {
        "age": args.age,
        "sex": args.sex,
        "chest_pain_type": args.chest_pain_type,
        "resting_bp": args.resting_bp,
        "cholesterol": args.cholesterol,
        "fasting_blood_sugar": args.fasting_blood_sugar,
        "max_heart_rate": args.max_heart_rate,
        "exercise_angina": args.exercise_angina,
        "oldpeak": args.oldpeak,
        "num_vessels": args.num_vessels,
    }
    probability = predict_risk(bundle, features)
    level = "higher" if probability >= 0.5 else "lower"
    print(f"Model used: {bundle['model_name']}")
    print(f"Estimated risk probability: {probability:.3f} ({probability:.1%})")
    print(f"This is on the {level} side of the 0.5 mark.")
    print("Note: trained on synthetic data for learning only, not medical advice.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Heart disease risk predictor (synthetic data, learning project)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_train_parser(subparsers)
    _add_predict_parser(subparsers)
    args = parser.parse_args(argv)

    if args.command == "train":
        return run_train(args)
    return run_predict(args)


if __name__ == "__main__":
    raise SystemExit(main())
