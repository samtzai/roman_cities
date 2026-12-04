import pandas as pd

from src.analysis_pipeline import AnalysisPipeline


def test_fold_merge_keeps_new_prediction_columns():
    df = pd.DataFrame({"City": list("abcd"), "x": [1.0, 2, 3, 4]})
    test = df.iloc[[1, 3]].copy()
    test["Corrected_Lat_M"] = [20.0, 40.0]
    out = AnalysisPipeline._merge_fold_predictions(df, test)
    assert out["Corrected_Lat_M"].tolist()[1::2] == [20.0, 40.0]
    assert out["Corrected_Lat_M"].isna().tolist()[0::2] == [True, True]
