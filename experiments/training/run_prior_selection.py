import argparse
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
import time

from experiments.analysis.analyze_prior_configs import build_configs


def remaining_time():
    end_time = os.environ.get("SLURM_JOB_END_TIME")
    if end_time is None:
        return float("inf")
    return max(0.0, float(end_time) - time.time())


def init_queue(conn):
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                config TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'pending',
                job_id TEXT,
                started_at TEXT,
                finished_at TEXT,
                return_code INTEGER
            )
        """)

        conn.executemany(
            "INSERT OR IGNORE INTO jobs (config) VALUES (?)",
            [(name,) for name in build_configs()]
        )


def claim_job(conn, job_id):
    with conn:
        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute("""
            SELECT config
            FROM jobs
            WHERE status = 'pending'
            ORDER BY config
            LIMIT 1
        """).fetchone()

        if row is None:
            return None

        config = row[0]

        conn.execute("""
            UPDATE jobs
            SET status = 'running',
                job_id = ?,
                started_at = CURRENT_TIMESTAMP
            WHERE config = ?
        """, (job_id, config))

    return config


def finish_job(conn, config, return_code):
    status = "done" if return_code == 0 else "failed"

    with conn:
        conn.execute("""
            UPDATE jobs
            SET status = ?,
                finished_at = CURRENT_TIMESTAMP,
                return_code = ?
            WHERE config = ?
        """, (status, return_code, config))

def recover_jobs(conn, current_job_id):

    rows = conn.execute("""
        SELECT config, job_id, started_at
        FROM jobs
        WHERE status = 'running'
          AND job_id != ?
    """, (current_job_id,)).fetchall()

    if not rows:
        return

    job_ids = sorted({row[1] for row in rows})

    result = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j", ",".join(job_ids),
            "--format=JobIDRaw,State%40",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print("Could not check Slurm job states.")
        return

    states = {}

    for line in result.stdout.splitlines():
        job_id, _, state = line.strip().partition("|")

        if state.strip():
            states[job_id] = state.split()[0].rstrip("+")

    finished_states = {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
        "DEADLINE",
    }

    with conn:
        for config, job_id, started_at in rows:

            if states.get(job_id) in finished_states:

                result = conn.execute("""
                    UPDATE jobs
                    SET status = 'pending',
                        job_id = NULL,
                        started_at = NULL,
                        finished_at = NULL,
                        return_code = NULL
                    WHERE config = ?
                      AND status = 'running'
                      AND job_id = ?
                      AND started_at = ?
                """, (config, job_id, started_at))

                if result.rowcount > 0:
                    print(f"Recovered {config} from job {job_id}")
                    

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--method", choices=["st", "reinforce"], required=True)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    freeze_name = "frozen" if args.freeze_backbone else "unfrozen"
    save_dir = Path("results/prior_selection") / (f"{args.method}_{freeze_name}_seed{args.seed}")
    save_dir.mkdir(parents=True, exist_ok=True)
    db_path = save_dir / "queue.db"

    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))

    ckpt = (
        "results/training/"
        "scm_classification_imp_weight0_epoch4_v2/"
        "best_ckpt.pt"
    )

    conn = sqlite3.connect(db_path, timeout=60)

    try:
        init_queue(conn)

        while not stop_requested:

            config = claim_job(conn, job_id)

            if config is None:
                print("No pending configurations.")
                break

            print(f"Job {job_id}: training {config}", flush=True)

            cmd = [
                sys.executable,
                "-u",
                "-m",
                "experiments.training.train_feature_selection",
                "--method", args.method,
                "--prior", "scm",
                "--prior-config", config,
                "--task-kind", "classification",
                "--epochs", "2",
                "--batch-size", "16",
                "--topk-frac", "0.5",
                "--tau", "1.0",
                "--val-every", "2000",
                "--seed", str(args.seed),
                "--init-ckpt", ckpt,
            ]

            if args.freeze_backbone:
                cmd.append("--freeze-backbone")

            try:
                result = subprocess.run(cmd)
                return_code = result.returncode
            except OSError as exc:
                print(f"Could not start training: {exc}")
                return_code = 1

            finish_job(conn, config, return_code)

            print(
                f"Finished {config}: return_code={return_code}",
                flush=True,
            )

    finally:
        conn.close()


if __name__ == "__main__":
    main()