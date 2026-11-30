import argparse
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modules.preparation import as_number, read_raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", type=Path, required=True)
    path = parser.parse_args().test_path

    test = read_raw(path)
    y = as_number(test["rent_rub"])
    model = joblib.load(Path(__file__).resolve().parent / "models" / "best_model.joblib")
    pred = model.predict(test.drop(columns="rent_rub"))
    scores = (f"R2={r2_score(y, pred)}|MAE={mean_absolute_error(y, pred)}"
              f"|RMSE={root_mean_squared_error(y, pred)}")
    test["predict"] = pred
    test.to_csv(path.with_name(path.stem + "_predicts.csv"), sep=";", encoding="utf-8",
                index=False, lineterminator="\n")
    path.with_name(path.stem + "_metrics.txt").write_text(scores, encoding="utf-8")
    print(scores)


if __name__ == "__main__":
    main()
