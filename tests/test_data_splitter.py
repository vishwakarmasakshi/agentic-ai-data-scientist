import pandas as pd

from core.data_splitter import split_dataset



def test_data_splitter():
    df = pd.DataFrame({
        "CustomerId": range(100),
        "Age": range(20, 120),
        "Exited": [0, 1] * 50
    })

    result = split_dataset(
        df,
        target="Exited",
        problem_type="binary_classification",
        excluded_columns=["CustomerId"]
    )

    train = set(result["X_train"].index)
    val = set(result["X_val"].index)
    test = set(result["X_test"].index)

    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15

    assert not train.intersection(val)
    assert not train.intersection(test)
    assert not val.intersection(test)

    assert len(train | val | test) == 100

    print("Training size:", len(train))
    print("Validation size:", len(val))
    print("Testing size:", len(test))

    print("No overlapping row indices found")
    print("All data splitting tests passed!")
