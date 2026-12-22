import pandas as pd

from data_service import (
    ANALYSIS_FILE,
    FEATURES,
    TRAINING_FILE,
    get_expected,
    get_rules,
    load_data,
    normalize,
)
from neural_network import NeuralNetwork


def check_network(
    network: NeuralNetwork,
    X: pd.DataFrame,
    X_norm: pd.DataFrame,
    expected: pd.Series,
) -> pd.DataFrame:
    result = X.copy()
    result["Expected"] = expected
    result["Probability"] = network.predict_proba(X_norm)["O1"].round(4)
    result["Prediction"] = network.predict(X_norm)["O1"]
    result["Correct"] = result["Expected"] == result["Prediction"]
    return result


def show(title: str, result: pd.DataFrame) -> None:
    print(title)
    print(result.to_string())
    print(f"Правильних відповідей: {result['Correct'].sum()} з {len(result)}")
    print()


def main() -> None:
    #2
    df = load_data(TRAINING_FILE)
    X = df[["Download", "Upload", "PacketLoss"]]
    y = df[["Expected"]].rename(columns={"Expected": "O1"})

    #3
    X_min = X.min()
    X_max = X.max()
    X_norm = normalize(X, X_min, X_max)
    print("Нормалізовані дані:")
    print(X_norm.head())
    print()

    #5
    network = NeuralNetwork()
    network.train(X_norm, y, epochs=10000)
    print()

    #6
    show("Перевірка на wifi_training.csv:", check_network(network, X, X_norm, df["Expected"]))

    #7
    rules = get_rules(df)
    print(
        f"Якісний Wi-Fi: Download >= {rules['Download']}, "
        f"Upload >= {rules['Upload']}, PacketLoss <= {rules['PacketLoss']}"
    )
    print()

    X_new = load_data(ANALYSIS_FILE)[FEATURES]
    X_new_norm = normalize(X_new, X_min, X_max)
    show(
        "Перевірка на wifi_analysis.csv:",
        check_network(network, X_new, X_new_norm, get_expected(X_new, rules)),
    )


if __name__ == "__main__":
    main()
