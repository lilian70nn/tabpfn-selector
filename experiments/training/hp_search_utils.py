import copy
import hashlib
import json
import os
import subprocess
import time
from functools import partial
from pathlib import Path

import torch
from optuna.trial import TrialState
from torch.utils.data import DataLoader
import sqlalchemy as sa
from contextlib import contextmanager
from functools import wraps

from experiments.config import SCM_PRIOR, LINEAR_PRIOR
from src.data.datasets import SyntheticTaskDataset
from src.data.scm_task_v2.task import SCMTask
from src.data.linear_task import LinearTask
from src.data.collate import collate_tasks


SQLITE_TIMEOUT = 60.0
SQLITE_MAX_RETRIES = 5

METADATA = sa.MetaData()
CLAIMS = sa.Table(
    "backbone_search_claims", METADATA,
    sa.Column("study_name", sa.String(200), primary_key=True),
    sa.Column("config_key", sa.String(64), primary_key=True),
    sa.Column("params_json", sa.Text, nullable=False),
    sa.Column("status", sa.String(20), nullable=False),
    sa.Column("trial_number", sa.Integer, nullable=False),
    sa.Column("owner", sa.String(120), nullable=False),
    sa.Column("slurm_job_id", sa.String(80), nullable=False),
    sa.Column("heartbeat", sa.Float, nullable=False),
    sa.Column("output_path", sa.Text, nullable=False),
    sa.Column("metrics_json", sa.Text),
)

def make_loaders(args):
    if args.prior == "scm":
        prior = copy.deepcopy(SCM_PRIOR)
        prior["generate_importance"] = args.use_importance
        prior["importance_method"] = args.importance_method
        task_factory = SCMTask
    else:
        prior = copy.deepcopy(LINEAR_PRIOR)
        task_factory = LinearTask

    if args.task_kind == "classification":
        train_dataset = SyntheticTaskDataset(num_tasks=105500, task_factory=task_factory, task_kind="classification",
                                             min_classes=2, max_classes=4, base_seed=0, task_kwargs=prior)
        val_dataset = SyntheticTaskDataset(num_tasks=10000, task_factory=task_factory, task_kind="classification",
                                           min_classes=2, max_classes=4, base_seed=105500, task_kwargs=prior)
    else:
        train_dataset = SyntheticTaskDataset(num_tasks=102500, task_factory=task_factory, task_kind="regression",
                                             base_seed=0, task_kwargs=prior)
        val_dataset = SyntheticTaskDataset(num_tasks=10000, task_factory=task_factory, task_kind="regression",
                                           base_seed=102500, task_kwargs=prior)

    generator = torch.Generator().manual_seed(args.seed)
    collate = partial(collate_tasks, use_selector=args.use_importance)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                              num_workers=2, pin_memory=True, persistent_workers=True, collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=collate)
    return train_loader, val_loader, generator


def config_key(params):
    data = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()

def retry_on_locked(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        for attempt in range(SQLITE_MAX_RETRIES):
            try:
                return func(*args, **kwargs)
            except sa.exc.OperationalError as exc:
                message = str(exc).lower()
                if ("database is locked" not in message and "database is busy" not in message and "database table is locked" not in message):
                    raise
                if attempt == SQLITE_MAX_RETRIES - 1:
                    raise
                delay = min(2 ** attempt, 30)
                print(f"[database locked] retrying in {delay}s", flush=True,)
                time.sleep(delay)
    return wrapper


@contextmanager
def write_transaction(engine):
    with engine.connect() as conn:
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


@retry_on_locked
def setup_database(engine):
    with write_transaction(engine) as conn:
        METADATA.create_all(conn)

@retry_on_locked
def reserve_config(engine, study_name, params, trial, owner, job_id, output_path):
    key = config_key(params)
    now = time.time()

    values = dict(
        study_name=study_name,
        config_key=key,
        params_json=json.dumps(params),
        status="RUNNING",
        trial_number=trial.number,
        owner=owner,
        slurm_job_id=job_id,
        heartbeat=now,
        output_path=str(output_path),
        metrics_json=None,
    )

    try:
        with write_transaction(engine) as conn:
            row = conn.execute(
                sa.select(CLAIMS).where(CLAIMS.c.study_name == study_name, CLAIMS.c.config_key == key,)
            ).mappings().first()
            if row is None:
                conn.execute(sa.insert(CLAIMS).values(**values))
                return True
            if row["status"] != "FAILED":
                return False
            conn.execute(
                sa.update(CLAIMS).where(CLAIMS.c.study_name == study_name, CLAIMS.c.config_key == key,).values(**values)
            )
            return True
    except sa.exc.IntegrityError:
        return False

@retry_on_locked
def update_claim(
    engine, study_name, params, owner,
    status, metrics=None
):
    with write_transaction(engine) as conn:
        result = conn.execute(
            sa.update(CLAIMS).where(
                CLAIMS.c.study_name == study_name,
                CLAIMS.c.config_key == config_key(params),
                CLAIMS.c.owner == owner,
                CLAIMS.c.status == "RUNNING",
            ).values(
                status=status,
                heartbeat=time.time(),
                metrics_json=(json.dumps(metrics) if metrics is not None else None),
            )
        )
        if result.rowcount != 1:
            raise RuntimeError("Configuration ownership was lost.")


@retry_on_locked
def update_heartbeat(engine, study_name, params, owner):
    with write_transaction(engine) as conn:
        conn.execute(
            sa.update(CLAIMS).where(
                CLAIMS.c.study_name == study_name,
                CLAIMS.c.config_key == config_key(params),
                CLAIMS.c.owner == owner,
                CLAIMS.c.status == "RUNNING",
            ).values(
                heartbeat=time.time()
            )
        )


def heartbeat_loop(engine, study_name, params, owner, stop_event):
    while not stop_event.wait(60):
        try:
            update_heartbeat(engine, study_name, params, owner)
        except Exception as exc:
            print(f"[heartbeat warning] {exc}", flush=True)


def slurm_job_finished(job_id):
    if not job_id:
        return False

    try:
        queue = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"],
                               capture_output=True, text=True, timeout=20)
        if queue.returncode != 0:
            return False
        if queue.stdout.strip():
            return False

        accounting = subprocess.run(["sacct", "-n", "-P", "-X", "-j", job_id, "--format=State"],
                                    capture_output=True, text=True, timeout=20)
        if accounting.returncode != 0 or not accounting.stdout.strip():
            return False

        state = accounting.stdout.strip().splitlines()[0].split("|")[0].split()[0].split("+")[0]
        return state in {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY",
                         "PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    except (OSError, subprocess.TimeoutExpired):
        return False


def recover_interrupted(engine, study, study_name):
    with engine.connect() as conn:
        rows = [dict(row) for row in conn.execute(
            sa.select(CLAIMS).where(CLAIMS.c.study_name == study_name, CLAIMS.c.status == "RUNNING")
        ).mappings()]

    trial_states = {trial.number: trial.state for trial in study.get_trials(deepcopy=False)}

    for row in rows:
        number = row["trial_number"]
        if trial_states.get(number) == TrialState.COMPLETE:
            ckpt_path = Path(row["output_path"]) / "best_ckpt.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                metrics = {"best_step": int(ckpt["step"]),
                           "val_metrics": {k: float(v) for k, v in ckpt["val_metrics"].items()}}
                update_claim(engine, study_name, json.loads(row["params_json"]), row["owner"], "COMPLETE", metrics)
            continue

        if time.time() - row["heartbeat"] < 180 or not slurm_job_finished(row["slurm_job_id"]):
            continue

        params = json.loads(row["params_json"])
        try:
            study.tell(number, state=TrialState.FAIL, skip_if_finished=True)
            update_claim(engine, study_name, params, row["owner"], "FAILED")
            print(f"[recovered] interrupted trial {number}; configuration can be retried", flush=True)
        except Exception as exc:
            print(f"[recovery warning] trial {number}: {exc}", flush=True)


def remaining_seconds():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return float("inf")

    result = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%L"],
                            capture_output=True, text=True, timeout=20)
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError("Cannot determine remaining SLURM wall time.")

    value = result.stdout.strip()
    if value.upper() in {"UNLIMITED", "NOT_SET"}:
        return float("inf")

    days = 0
    if "-" in value:
        day_part, value = value.split("-", 1)
        days = int(day_part)

    pieces = [int(x) for x in value.split(":")]
    if len(pieces) == 3:
        hours, minutes, seconds = pieces
    elif len(pieces) == 2:
        hours, minutes, seconds = 0, *pieces
    else:
        raise RuntimeError(f"Unknown SLURM time format: {value}")

    return days * 86400 + hours * 3600 + minutes * 60 + seconds

