import argparse
import pandas as pd
from src.preprocessing.infer import infer_categorical_columns
from src.orchestration.run_all import generate_and_evaluate
from src.utils.seed import set_seed

def main():
    set_seed()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--label_col", required=True)
    parser.add_argument("--categorical_cols", nargs="*")
    parser.add_argument("--output", default="best_augmented_tabular.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    cats = args.categorical_cols or infer_categorical_columns(df, args.label_col)
    generate_and_evaluate(df, args.label_col, cats, args.output)

if __name__ == "__main__":
    main()
