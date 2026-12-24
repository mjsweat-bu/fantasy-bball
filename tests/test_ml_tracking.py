"""fbb.ml.tracking: settings mapping and a local MLflow round trip. No network, no Neon."""
import pytest

from fbb.ml import tracking

NEON = {
    "NEON_S3_ENDPOINT_URL": "https://br-x.storage.c-8.us-east-2.aws.neon.tech",
    "NEON_S3_REGION": "us-east-2",
    "NEON_S3_ACCESS_KEY_ID": "nak_test",
    "NEON_S3_SECRET_ACCESS_KEY": "nsk_test",
}


def test_s3_env_empty_when_not_configured():
    assert tracking.s3_env({}) == {}


def test_s3_env_maps_neon_credential_to_boto3_names():
    env = tracking.s3_env(NEON)
    assert env["AWS_ACCESS_KEY_ID"] == "nak_test"
    assert env["AWS_SECRET_ACCESS_KEY"] == "nsk_test"
    assert env["AWS_DEFAULT_REGION"] == "us-east-2"
    assert env["MLFLOW_S3_ENDPOINT_URL"] == env["AWS_ENDPOINT_URL_S3"] == NEON["NEON_S3_ENDPOINT_URL"]
    assert env["AWS_REQUEST_CHECKSUM_CALCULATION"] == "when_required"


def test_s3_env_partial_config_names_what_is_missing():
    partial = {k: v for k, v in NEON.items() if k != "NEON_S3_SECRET_ACCESS_KEY"}
    with pytest.raises(RuntimeError, match="NEON_S3_SECRET_ACCESS_KEY"):
        tracking.s3_env(partial)


def test_tracking_uri_local_fallback():
    uri = tracking.tracking_uri({})
    assert uri.startswith("sqlite:///") and uri.endswith("mlruns/mlflow.db")


@pytest.mark.parametrize("given", ["postgresql://u:p@h/mlflow?sslmode=require", "postgres://u:p@h/mlflow?sslmode=require"])
def test_tracking_uri_uses_psycopg2(given):
    assert tracking.tracking_uri({"MLFLOW_TRACKING_URI": given}) == "postgresql+psycopg2://u:p@h/mlflow?sslmode=require"


def test_tracking_uri_keeps_explicit_driver_and_other_stores():
    for uri in ("postgresql+psycopg2://u:p@h/db", "sqlite:///x.db", "databricks"):
        assert tracking.tracking_uri({"MLFLOW_TRACKING_URI": uri}) == uri


def test_artifact_location():
    assert tracking.artifact_location("projections", {"MLFLOW_ARTIFACT_ROOT": "s3://fbb-mlflow/mlruns/"}) \
        == "s3://fbb-mlflow/mlruns/projections"
    local = tracking.artifact_location("projections", {})
    assert local.startswith("file://") and local.endswith("mlruns/artifacts/projections")


def test_describe_hides_password():
    shown = tracking.describe("postgresql+psycopg2://mlflow_owner:s3cret@ep-x.neon.tech/mlflow?sslmode=require")
    assert "s3cret" not in shown and "sslmode" not in shown
    assert shown == "postgresql+psycopg2://mlflow_owner@ep-***.neon.tech/mlflow"
    real = tracking.describe("postgresql://u:p@ep-quiet-river-xy12.c-8.us-east-2.aws.neon.tech/mlflow")
    assert "quiet" not in real and real.endswith("@ep-***.c-8.us-east-2.aws.neon.tech/mlflow")


def test_process_env_turns_telemetry_off_unless_set():
    assert tracking.process_env({})["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert "MLFLOW_DISABLE_TELEMETRY" not in tracking.process_env({"MLFLOW_DISABLE_TELEMETRY": "false"})
    assert "MLFLOW_DISABLE_TELEMETRY" not in tracking.process_env({"DO_NOT_TRACK": "false"})
    assert tracking.process_env(NEON)["AWS_ACCESS_KEY_ID"] == "nak_test"


def test_run_tags():
    git = {"git_sha": "abc123", "git_branch": "ml-phase0", "git_dirty": "false"}
    tags = tracking.run_tags(data_cutoff="2026-12-16", feature_version=1, extra={"purpose": "test"}, git=git)
    assert tags["git_sha"] == "abc123" and tags["data_cutoff"] == "2026-12-16"
    assert tags["feature_version"] == "1" and tags["purpose"] == "test" and "host_os" in tags
    assert "data_cutoff" not in tracking.run_tags(git=git)


def test_git_state_outside_a_repo(tmp_path):
    assert tracking.git_state(tmp_path)["git_sha"] == ""


def test_local_round_trip(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")       # not in the slim cloud install
    monkeypatch.setattr(tracking, "LOCAL_DIR", tmp_path / "mlruns")
    with tracking.start_run("unit-test", run_name="t", data_cutoff="2026-12-16", env={}) as run:
        mlflow.log_metric("score", 0.5)
        mlflow.log_text("hello", "notes/hello.txt")
    got = mlflow.MlflowClient().get_run(run.info.run_id)
    assert got.data.metrics["score"] == 0.5
    assert got.data.tags["data_cutoff"] == "2026-12-16"
    assert run.info.artifact_uri.startswith((tmp_path / "mlruns" / "artifacts" / "unit-test").as_uri())
    assert mlflow.artifacts.load_text(f"{run.info.artifact_uri}/notes/hello.txt") == "hello"


def test_git_state_counts_untracked_code_but_not_notebooks(tmp_path):
    import subprocess
    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "notebooks").mkdir()
    (tmp_path / "notebooks" / "scratch.ipynb").write_text("{}", encoding="utf-8")
    assert tracking.git_state(tmp_path)["git_dirty"] == "false"
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "new_model.py").write_text("x = 1\n", encoding="utf-8")
    assert tracking.git_state(tmp_path)["git_dirty"] == "true"
