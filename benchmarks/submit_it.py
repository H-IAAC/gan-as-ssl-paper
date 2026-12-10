import argparse
import fcntl
import subprocess
from pathlib import Path
from typing import Dict
import pandas as pd
import ray
from dataclasses import dataclass
from minerva.utils.typing import PathLike
import shutil
from tempfile import NamedTemporaryFile
import pandasql as ps
import sqlitedict


def df_to_sqlite(
    df: pd.DataFrame,
    db_file: PathLike,
    table_name: str = "experiments",
    index_col="execution/uid",
):
    with sqlitedict.SqliteDict(
        filename=db_file, autocommit=True, tablename=table_name
    ) as db:
        for _, entry in df.to_dict(orient="index").items():
            db[entry[index_col]] = entry


def sqlite_to_df(
    db_file: PathLike,
    table_name: str = "experiments",
) -> pd.DataFrame:

    with sqlitedict.SqliteDict(filename=db_file, tablename=table_name) as db:
        items = list(db.values())

    return pd.DataFrame(items)


def write_on_db(
    db_file: PathLike, index: str, data: dict, table_name: str = "experiments"
):
    with sqlitedict.SqliteDict(
        filename=db_file, autocommit=True, tablename=table_name
    ) as db:
        db[index] = data


def read_from_db(
    db_file: PathLike, index: str, table_name: str = "experiments"
) -> dict:
    with sqlitedict.SqliteDict(filename=db_file, tablename=table_name) as db:
        return db[index]

def _exp_print(exp, *args, **kwargs):
    print(f"[{exp}] ", *args, **kwargs)


# @ray.remote
def ray_func(
    db_file: PathLike,
    execution_id: str,
    tablename: str = "experiments",
    force: bool = False,
) -> dict:
    def exp_print(*args, **kwargs):
        print(f"[{execution_id}] ", *args, **kwargs)
  
    
    # Open the database and read the row
    with sqlitedict.SqliteDict(
        filename=db_file, tablename=tablename, autocommit=True
    ) as db:
        row = db[execution_id]

        # execution/status can be (completed, running, failed, unknown)
        if row["execution/status"] == "completed":
            if not force:
                exp_print(f"Skipping completed execution: {execution_id}")
                return row
            exp_print(f"Re-running {execution_id} due to --force flag.")
        elif row["execution/status"] == "running":
            exp_print(f"Skipping running execution: {execution_id}")
            return row

        elif row["execution/status"] == "failed":
            exp_print(f"Retrying failed execution: {execution_id}")

        else:  # unknown and any other state
            exp_print(f"Running new execution: {execution_id}")

        # Set the status to running
        row["execution/status"] = "running"
        db[execution_id] = row


    try:
        # Create the root directory for the experiment
        root_dir = Path(row["execution/root_dir"])
        root_dir.mkdir(parents=True, exist_ok=True)

        # Create the checkpoint directory (remove any existing ckpt)
        ckpt_dir = root_dir / "checkpoints"
        if ckpt_dir.exists():
            exp_print(f"Removing existing checkpoint directory: {ckpt_dir}")
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Create the log file
        log_file = root_dir / "log.txt"
        
        # Run the experiment
        cmd_to_run = row["execution/bash_command"]
        exp_print(f"Running command: '{cmd_to_run}'")
        exp_print(f"Check log file at: {log_file}")

        # Run the experiment
        with log_file.open("w") as log:
            # Run the command
            process = subprocess.Popen(
                cmd_to_run,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                shell=True,
                bufsize=1,
            )

            # Keep track of the output
            for i, line in enumerate(process.stdout):  # type: ignore
                # print(line, end="")
                log.write(line)
                if i % 100 == 0:
                    log.flush()
                    print(line, end="", flush=True)
                else:
                    print(line, end="", flush=False)

            # Wait for the process to finish
            process.wait()

        # Check the return code
        if process.returncode != 0:
            exp_print(f"Command failed with return code {process.returncode}")
            row["execution/status"] = "failed"
            raise subprocess.CalledProcessError(process.returncode, cmd_to_run)
        else:
            exp_print("Command completed successfully.")
            row["execution/status"] = "completed"
    except Exception as e:
        print(f"Error running experiment {execution_id}: {e}")
        row["execution/status"] = "failed"
        raise e

    finally:
        write_on_db(db_file, execution_id, row)

    return row

def update_csv_from_db(db_file: PathLike, csv_file: PathLike):
    df = sqlite_to_df(db_file)
    df.to_csv(csv_file, index=False)
    print(f"Updated CSV file: {csv_file}")


def main() -> None:
    """
    Main function to orchestrate experiment processing using either multiprocessing or Ray.

    Command line arguments:
    - Experiment directory: the directory containing experiment YAML files.
    - Parallelism control: controls local multiprocessing or Ray GPU fractions.
    - Ray execution options: flag to use Ray and provide Ray cluster address.
    - Checkpoint removal: option to remove the checkpoint directory after job completion.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Process experiment files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "experiments_csv",
        type=str,
        help="CSV file containing experiment configurations",
    )

    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="Number of workers to use for parallel execution (default: 1)",
    )
    parser.add_argument(
        "--use-ray",
        action="store_true",
        help="Use ray cluster for parallel execution.",
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        help="Address of Ray cluster (e.g., <ip>:<port>)",
        default="auto",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Query to filter experiments to run. Use SQL syntax.",
        default=None,
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force re-running of experiments independent of status",
    )
    
    # Parse the command line arguments
    args = parser.parse_args()
    df = pd.read_csv(args.experiments_csv)
    sqlite_file = Path("/tmp/experiments.sqlite")#Path(args.experiments_csv).with_suffix(".sqlite")

    if sqlite_file.exists():
        print(f"Removing existing SQLite file: {sqlite_file}")
        sqlite_file.unlink()
        # raise FileExistsError(f"SQLite file already exists: {sqlite_file}")

    print(f"Converting CSV to SQLite: {sqlite_file}...")
    df_to_sqlite(df, sqlite_file)

    futures = {}  # Keep track of futures to handle interrupt
    finished_futures = []

    try:
        # First, filter the experiments using the query
        if args.query:
            sql_query = f"SELECT * FROM experiments WHERE {args.query}"
            df = ps.sqldf(sql_query, {"experiments": df})
            if df is None:
                raise ValueError(f"Query '{args.query}' returned None.")
            print(f"Filtered experiments using query: {sql_query}")
            print(f"Matched {len(df)} rows!")

        if args.use_ray:
            num_gpus = 1 / args.workers
            print(
                f"Connecting to Ray cluster at '{args.ray_address}' with {num_gpus} GPUs per worker."
            )
            if args.ray_address == "auto":
                print("Initializing Ray with default settings.")
                ray.init()
            else:
                ray.init(address=args.ray_address)
            submit_func = ray.remote(num_gpus=num_gpus, num_cpus=1)(ray_func) #only one cpu per task
        else:
            # submit_func = multiprocessing_func
            raise NotImplementedError(
                "Local multiprocessing is not implemented yet."
            )

        for priority, group in df.groupby("execution/num_deps"):
            print(f" ---- Processing executions with num/deps={priority} ---- ")
            for _, row in group.iterrows():
                execution_id = row["execution/uid"]
                # Submit the task to Ray
                future = submit_func.options(  # type: ignore
                    name=f"{row['execution/id']}/{execution_id}"
                ).remote(sqlite_file, execution_id, "experiments", args.force)
                futures[execution_id] = future

            # Wait for results and handle any errors
            for execution_id, future in futures.items():
                try:
                    result_row = ray.get(future)
                    status = result_row["execution/status"]  # type: ignore
                    print(f"Experiment {execution_id}: {status.upper()}")
                except Exception as e:
                    print(f"Experiment {execution_id}: FAILED")
                finally:
                    update_csv_from_db(sqlite_file, args.experiments_csv)
                    finished_futures.append(future)
                
    except KeyboardInterrupt:
        print("\nKeyboard Interrupt detected! Cancelling running tasks...")
        
        with sqlitedict.SqliteDict(filename=sqlite_file, tablename="experiments") as db:
            for k, v in db.items():
                status = v["execution/status"]
                if status == "running":
                    print(f"Marking execution {k} as failed due to interrupt.")
                    v["execution/status"] = "failed"
                    db[k] = v
        raise

    finally:
        update_csv_from_db(sqlite_file, args.experiments_csv)
        
        print(f"Removing SQLite file: {sqlite_file}")
        sqlite_file.unlink()

        if args.use_ray:
            print("Shutting down Ray...")
            ray.shutdown()


if __name__ == "__main__":
    main()
