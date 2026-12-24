"""MLflow tracking on Neon: runs and the model registry in Postgres, artifacts in Neon Object Storage.

    from fbb.ml import tracking
    with tracking.start_run("projections", run_name="blend baseline", data_cutoff="2026-12-16",
                            feature_version="v1"):
        mlflow.log_metric("pts_deviance", 0.91)

    python -m fbb.ml.tracking --check     # round trip: log a run, artifact and model, read them back
    python -m fbb.ml.tracking --ui        # MLflow UI on http://127.0.0.1:5000 (only while you browse)

Settings come from .env (git-ignored, loaded by fbb.config); never print or log them:
  MLFLOW_TRACKING_URI         postgresql://mlflow_owner:...@<direct, non-pooled Neon host>/mlflow?sslmode=require
                              The direct host matters: MLflow's alembic migrations fail through PgBouncer.
  MLFLOW_ARTIFACT_ROOT        s3://fbb-mlflow/mlruns. Each experiment stores artifacts under <root>/<experiment>.
  NEON_S3_ENDPOINT_URL, NEON_S3_REGION, NEON_S3_ACCESS_KEY_ID, NEON_S3_SECRET_ACCESS_KEY
                              Neon Object Storage credential. They are copied to the AWS_* names boto3 reads in
                              the Python process that calls this module (and its subprocesses) only, so other
                              AWS tools on the machine are never pointed at Neon. A notebook that uses this
                              module keeps those AWS_* values until its kernel restarts.
  MLFLOW_DISABLE_TELEMETRY    MLflow's anonymous usage telemetry is off unless .env sets this (or DO_NOT_TRACK).

Without MLFLOW_TRACKING_URI everything stays local: runs in mlruns/mlflow.db (SQLite), artifacts in
mlruns/artifacts (both git-ignored). Offline tests and cloud sessions use that.

There is no always-on MLflow server: the client writes straight to Postgres and the bucket. A server would
hold connections open and keep the Neon compute awake, which burns free-plan compute hours.
"""
from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Mapping
from contextlib import contextmanager

from fbb import config

LOCAL_DIR = config.ROOT / "mlruns"
CODE_DIRS = ("src", "sql", "analysis", "tests", "requirements.txt")
NEON_S3_VARS = ("NEON_S3_ENDPOINT_URL", "NEON_S3_REGION", "NEON_S3_ACCESS_KEY_ID", "NEON_S3_SECRET_ACCESS_KEY")


def s3_env(env: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The AWS_* / MLFLOW_S3_* variables boto3 and MLflow need for Neon Object Storage, or {} if not configured.

    Neon's S3 subset rejects the default CRC checksums newer boto3 sends on every request, so checksums
    are only computed when an operation requires them.
    """
    present = [k for k in NEON_S3_VARS if env.get(k)]
    if not present:
        return {}
    missing = [k for k in NEON_S3_VARS if not env.get(k)]
    if missing:
        raise RuntimeError(f"Neon Object Storage is partly configured; set {', '.join(missing)} in .env")
    return {
        "MLFLOW_S3_ENDPOINT_URL": env["NEON_S3_ENDPOINT_URL"],
        "AWS_ENDPOINT_URL_S3": env["NEON_S3_ENDPOINT_URL"],
        "AWS_DEFAULT_REGION": env["NEON_S3_REGION"],
        "AWS_ACCESS_KEY_ID": env["NEON_S3_ACCESS_KEY_ID"],
        "AWS_SECRET_ACCESS_KEY": env["NEON_S3_SECRET_ACCESS_KEY"],
        "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
        "AWS_RESPONSE_CHECKSUM_VALIDATION": "when_required",
    }


def tracking_uri(env: Mapping[str, str] = os.environ) -> str:
    """Where runs are recorded: the Neon `mlflow` database, or a local SQLite file when unset.

    A plain postgresql:// URL gets the psycopg2 driver, as in fbb.db: SQLAlchemy 2.1 would otherwise
    pick psycopg 3, which this project doesn't install.
    """
    uri = env.get("MLFLOW_TRACKING_URI")
    if not uri:
        return f"sqlite:///{(LOCAL_DIR / 'mlflow.db').as_posix()}"
    for prefix in ("postgresql://", "postgres://"):
        if uri.startswith(prefix):
            return "postgresql+psycopg2://" + uri[len(prefix):]
    return uri


def artifact_location(experiment: str, env: Mapping[str, str] = os.environ) -> str:
    """Artifact folder for a new experiment: <MLFLOW_ARTIFACT_ROOT>/<experiment>, or local mlruns/artifacts."""
    root = env.get("MLFLOW_ARTIFACT_ROOT")
    if root:
        return f"{root.rstrip('/')}/{experiment}"
    return (LOCAL_DIR / "artifacts" / experiment).as_uri()


def describe(uri: str) -> str:
    """A tracking URI safe to print or paste: no password or query string, and the endpoint id masked."""
    if uri.startswith("sqlite:"):
        return uri
    from urllib.parse import urlsplit
    parts = urlsplit(uri)
    endpoint, _, domain = (parts.hostname or "").partition(".")
    host = f"{endpoint[:3]}***.{domain}" if domain else "***"
    return f"{parts.scheme}://{parts.username or ''}@{host}{parts.path}"


def git_state(root=config.ROOT) -> dict[str, str]:
    """Commit and branch of the code that produced a run; empty values when git isn't available."""
    def git(*args):
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return ""
        return out.stdout.strip() if out.returncode == 0 else ""
    # dirty = uncommitted or untracked changes in the code that can produce a run (not notebooks or docs)
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": str(bool(git("status", "--porcelain", "--", *CODE_DIRS))).lower(),
    }


def run_tags(data_cutoff=None, feature_version=None, extra: Mapping[str, str] | None = None,
             git: Mapping[str, str] | None = None) -> dict[str, str]:
    """Tags every run carries, so a number can always be traced to its code and data."""
    tags = dict(git if git is not None else git_state())
    tags["host_os"] = platform.system()
    if data_cutoff is not None:
        tags["data_cutoff"] = str(data_cutoff)
    if feature_version is not None:
        tags["feature_version"] = str(feature_version)
    tags.update({k: str(v) for k, v in (extra or {}).items()})
    return tags


def process_env(env: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Variables to set in this Python process (and so its subprocesses) before MLflow runs.

    The Neon storage credential under the AWS_* names boto3 reads, and MLflow's anonymous usage
    telemetry off unless .env turns it on.
    """
    out = s3_env(env)
    if "MLFLOW_DISABLE_TELEMETRY" not in env and "DO_NOT_TRACK" not in env:
        out["MLFLOW_DISABLE_TELEMETRY"] = "true"
    return out


def configure(experiment: str | None = None, env: Mapping[str, str] = os.environ) -> str | None:
    """Point MLflow at the tracking store and storage for this process; create the experiment if new.

    Returns the experiment id when an experiment is given.
    """
    import mlflow

    os.environ.update(process_env(env))
    uri = tracking_uri(env)
    if uri.startswith("sqlite:"):
        LOCAL_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if experiment is None:
        return None
    found = mlflow.get_experiment_by_name(experiment)
    exp_id = found.experiment_id if found else mlflow.create_experiment(
        experiment, artifact_location=artifact_location(experiment, env))
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


@contextmanager
def start_run(experiment: str, run_name: str | None = None, data_cutoff=None, feature_version=None,
              tags: Mapping[str, str] | None = None, env: Mapping[str, str] = os.environ, **kwargs):
    """mlflow.start_run in `experiment`, tagged with git state, data cutoff and feature version."""
    import mlflow

    configure(experiment, env)
    with mlflow.start_run(run_name=run_name, tags=run_tags(data_cutoff, feature_version, tags), **kwargs) as run:
        yield run


def check(experiment: str = "smoke-test") -> dict:
    """Round trip through the configured stores: log params, metrics, a file and a model; read them back.

    Registers the model as `fbb-smoke-test` with the alias `latest-check` and loads it back through the
    alias, so the registry is exercised too, then deletes that model version again.
    """
    import tempfile
    from pathlib import Path

    import mlflow
    import numpy as np
    from sklearn.linear_model import LinearRegression

    marker = f"fbb smoke test {np.random.default_rng().integers(1 << 30)}"
    X = np.arange(20, dtype=float).reshape(-1, 1)
    model = LinearRegression().fit(X, 2 * X.ravel() + 1)
    with start_run(experiment, run_name="tracking check", tags={"purpose": "smoke-test"}) as run:
        mlflow.log_param("n_rows", len(X))
        mlflow.log_metric("slope", float(model.coef_[0]))
        mlflow.log_text(marker, "check/marker.txt")
        info = mlflow.sklearn.log_model(model, name="model", input_example=X[:2])
    run_id = run.info.run_id

    with tempfile.TemporaryDirectory() as tmp:
        got = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="check/marker.txt",
                                                       dst_path=tmp)).read_text(encoding="utf-8")
    if got != marker:
        raise RuntimeError("artifact read back does not match what was written")
    loaded = mlflow.sklearn.load_model(info.model_uri)
    pred = float(loaded.predict([[10.0]])[0])
    if abs(pred - 21.0) > 1e-6:
        raise RuntimeError(f"reloaded model predicts {pred}, expected 21")

    client = mlflow.MlflowClient()
    version = mlflow.register_model(info.model_uri, "fbb-smoke-test")
    client.set_registered_model_alias("fbb-smoke-test", "latest-check", version.version)
    by_alias = mlflow.sklearn.load_model("models:/fbb-smoke-test@latest-check")
    if abs(float(by_alias.predict([[10.0]])[0]) - 21.0) > 1e-6:
        raise RuntimeError("model loaded through the registry alias predicts the wrong value")
    # the run (a few KB of artifacts) stays as a record; the registry entry doesn't need to pile up
    client.delete_model_version("fbb-smoke-test", version.version)

    return {"tracking": describe(mlflow.get_tracking_uri()), "run_id": run_id,
            "artifact_uri": run.info.artifact_uri, "model_version": version.version}


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="log and read back a test run, artifact and model")
    g.add_argument("--ui", action="store_true", help="start the MLflow UI against the configured stores")
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args(argv)
    if a.check:
        for k, v in check().items():
            print(f"{k}: {v}")
        print("OK: tracking store, artifact store and model registry all work")
    else:
        import sys
        os.environ.update(process_env())
        uri = tracking_uri()
        print(f"MLflow UI on http://127.0.0.1:{a.port}  (store: {describe(uri)}); Ctrl+C to stop")
        # the URI holds a password: pass it through the environment (read by `mlflow ui`), not the command line
        env = {**os.environ, "MLFLOW_BACKEND_STORE_URI": uri}
        # experiments created from the UI get artifact_location(...)'s root, not a proxied ./mlartifacts
        default_root = artifact_location("", os.environ).rstrip("/")
        subprocess.run([sys.executable, "-m", "mlflow", "ui", "--host", "127.0.0.1", "--port", str(a.port),
                        "--no-serve-artifacts", "--default-artifact-root", default_root], env=env)


if __name__ == "__main__":
    main()
