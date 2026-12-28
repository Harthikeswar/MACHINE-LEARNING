import argparse
import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Score new employees for attrition.")
    parser.add_argument("--input", required=True, help="Path to new_employees.csv")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV path")
    parser.add_argument("--model", default="attrition_model.joblib", help="Saved joblib artifact")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    artifact = joblib.load(args.model)

    pipeline = artifact["pipeline"] if isinstance(artifact, dict) else artifact
    threshold = float(artifact.get("threshold", 0.5)) if isinstance(artifact, dict) else 0.5

    probs = pipeline.predict_proba(df)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = df.copy()
    out["attrition_probability"] = probs
    out["attrition_prediction"] = preds
    out.to_csv(args.output, index=False)
    print(f"Saved {len(out)} predictions to {args.output}")


if __name__ == "__main__":
main()
