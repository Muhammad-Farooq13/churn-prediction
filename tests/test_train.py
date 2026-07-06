from src.churn.train import build_preprocessor, train_and_compare


def test_build_preprocessor_has_expected_transformers():
    preprocessor = build_preprocessor()
    transformer_names = [name for name, _, _ in preprocessor.transformers]
    assert "num" in transformer_names
    assert "cat" in transformer_names


def test_train_and_compare_fast_smoke_test(tmp_path, sample_raw_df):
    """Runs the real training path (not a mock) on a small dataset with a
    single fast model and n_iter=2, so it exercises the full pipeline --
    preprocessing, CV search, evaluation, model selection -- in under a
    couple of seconds rather than the multi-minute full grid used for the
    final production model."""
    data_path = tmp_path / "mini_churn.csv"
    sample_raw_df.to_csv(data_path, index=False)

    summary = train_and_compare(
        n_iter=2, model_names=["logistic_regression"], data_path=data_path, save_artifacts=False
    )

    assert summary["best_model"] == "logistic_regression"
    assert "test_roc_auc" in summary["models"]["logistic_regression"]
    assert 0.0 <= summary["models"]["logistic_regression"]["test_roc_auc"] <= 1.0
    assert summary["_fitted_pipeline"] is not None
