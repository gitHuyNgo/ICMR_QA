import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic

from checkpoint import backup_checkpoint, merge_checkpoint, open_checkpoint, worker_lock
from model import (
    GENERATOR, TASKS, VERIFIER, Gateway, GatewayError, GatewayRejected, RequestGate,
    image_url, json_text, load_prompts, log, render, validate_generation, validate_verification,
)
from sea1000 import HERE, Sea1000, dataset_root


VILAO_BASE_URL = "https://api.vilao.ai/v1"
ENTITIES_PER_WORKER = 250
MAX_CONCURRENCY = 2 * len(TASKS)
WORKER_NAMES = ("HuyPham", "HuyNguyen", "ToanPham", "HungHoang")


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                            dir=path.parent, prefix=f".{path.name}-") as temporary:
        temporary_path = Path(temporary.name)
        try:
            for line in lines:
                temporary.write(line + "\n")
        except BaseException:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def init_database(db, config, resume_from=None):
    with db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS batches (
                entity_id TEXT NOT NULL, image_id TEXT NOT NULL, prompt TEXT NOT NULL,
                input_hash TEXT NOT NULL, generated TEXT NOT NULL, verified TEXT,
                PRIMARY KEY (image_id, prompt)
            );
        """)
        db.execute("INSERT OR IGNORE INTO settings (id, value) VALUES (1, ?)", (config,))
        if db.execute("SELECT value FROM settings WHERE id = 1").fetchone()[0] != config:
            raise ValueError("Checkpoint settings changed. Use a new --out directory.")
        if resume_from is not None:
            return merge_checkpoint(db, resume_from)
        return 0


def pending_entities(db, entity_ids, images, *, verify):
    query = "SELECT entity_id, image_id, prompt FROM batches"
    if verify:
        query += " WHERE verified IS NOT NULL"
    completed = set(db.execute(query))
    return [
        entity_id for entity_id in entity_ids
        if any((entity_id, image_id, prompt) not in completed
               for image_id in images[entity_id] for prompt in TASKS)
    ]


def read_batch(db, image_id, prompt):
    return db.execute(
        "SELECT input_hash, generated, verified FROM batches WHERE image_id = ? AND prompt = ?",
        (image_id, prompt),
    ).fetchone()


def generate_batch(db, gateway, template, prompt, entity, image_id, kb, previous_targets, get_image):
    verify_prompt, effort, parameter, count, _, level = TASKS[prompt]
    variables = {"entity_name": entity["entity_name"], "image_id": image_id, "kb": kb, parameter: count}
    if level is not None:
        variables["used_targets"] = json_text(previous_targets)
    message = render(template, **variables)
    image_hash, get_url = get_image
    input_hash = sha256((image_hash + message).encode("utf-8")).hexdigest()
    checkpoint = read_batch(db, image_id, prompt)
    if checkpoint is None:
        items = gateway.ask(GENERATOR, effort, message, get_url(),
                            lambda result: validate_generation(result, prompt, image_id), f"{image_id} {prompt}")
        with db:
            db.execute("INSERT OR IGNORE INTO batches VALUES (?, ?, ?, ?, ?, ?)", (
                entity["entity_id"], image_id, prompt, input_hash, json_text(items), None if items else "[]",
            ))
        log(f"{image_id} {prompt} saved ({len(items)} questions)")
        checkpoint = read_batch(db, image_id, prompt)
    saved_hash, generated, verified = checkpoint
    if saved_hash != input_hash:
        raise ValueError(f"Inputs changed for {image_id} {prompt}. Use a new --out directory.")
    return json.loads(generated), verified, verify_prompt


def verify_batch(db, gateway, template, prompt, verify_prompt, image_id, kb, items, source_ids, get_url):
    questions = [{key: value for key, value in item.items() if key not in {"target", "reasoning_type"}}
                 for item in items]
    message = render(template, image_id=image_id, kb=kb, questions=json_text(questions))
    verification = gateway.ask(VERIFIER, "medium", message, get_url(),
                               lambda result: validate_verification(result, questions, verify_prompt, source_ids),
                               f"{image_id} {verify_prompt}")
    with db:
        db.execute("UPDATE batches SET verified = ? WHERE image_id = ? AND prompt = ? AND verified IS NULL",
                   (json_text(verification), image_id, prompt))
    log(f"{image_id} {verify_prompt} saved ({len(verification)} verdicts)")


def _image_input(raw):
    lock = Lock()
    encoded = None

    def get_url():
        nonlocal raw, encoded
        with lock:
            if encoded is None:
                encoded = image_url(raw)
                raw = None
            return encoded

    return sha256(raw).hexdigest(), get_url


def _submit_entity(dataset, entity_id, knowledge, db_path, gateways, prompts, pool, *, verify, gate):
    entity = dataset.entities[entity_id]
    kb = json_text(knowledge)
    source_ids = {row["subpassage_id"] for row in knowledge} if verify else None
    images = {image_id: _image_input(dataset.image(image_id)) for image_id in dataset.images[entity_id]}

    def process_prompt(prompt):
        # Each prompt owns its session, SQLite connection and ordered target history.
        gateway = gateways[prompt]
        targets = [] if TASKS[prompt][-1] is not None else None
        failures = 0
        with closing(sqlite3.connect(db_path)) as db:
            for index, (image_id, image_input) in enumerate(images.items(), start=1):
                if gate.stopped.is_set():
                    break
                stage = prompt
                try:
                    items, verified, verify_prompt = generate_batch(
                        db, gateway, prompts[prompt], prompt, entity, image_id, kb, targets, image_input,
                    )
                    if targets is not None:
                        targets.extend(item["target"] for item in items)
                    if verify and verified is None and not gate.stopped.is_set():
                        stage = verify_prompt
                        verify_batch(db, gateway, prompts[verify_prompt], prompt, verify_prompt,
                                     image_id, kb, items, source_ids, image_input[1])
                except CancelledError:
                    break
                except GatewayRejected:
                    gate.cancel()
                    raise
                except GatewayError as exc:
                    log(exc, error=True)
                    failures += 1
                    if stage == prompt and targets is not None:
                        if index < len(images):
                            log(f"{entity_id} {prompt}: deferred {len(images) - index} later image(s) "
                                "until resume to preserve target order", error=True)
                        break
        return failures

    return [pool.submit(process_prompt, prompt) for prompt in TASKS]


@dataclass
class _EntityRun:
    entity_id: str
    gateways: dict
    started: float
    remaining: int = len(TASKS)
    failures: int = 0


def process_entities(dataset, entity_ids, knowledge, db_path, gateway_groups, prompts, pool, *, verify, gate):
    queue = iter(enumerate(entity_ids, start=1))
    pending = {}

    def start_next(gateways):
        next_entity = next(queue, None)
        if next_entity is None or gate.stopped.is_set():
            return
        index, entity_id = next_entity
        run = _EntityRun(entity_id, gateways, monotonic())
        log(f"[{index}/{len(entity_ids)}] {entity_id} start")
        for future in _submit_entity(dataset, entity_id, knowledge[entity_id], db_path, gateways,
                                     prompts, pool, verify=verify, gate=gate):
            pending[future] = run

    total = 0
    # On Windows an indefinite condition wait can defer Ctrl+C until a whole prompt finishes.
    timeout = 0.5 if os.name == "nt" else None
    try:
        for gateways in gateway_groups:
            start_next(gateways)
        while pending:
            finished, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in finished:
                run = pending.pop(future)
                run.failures += future.result()
                run.remaining -= 1
                if not run.remaining:
                    total += run.failures
                    log(f"{run.entity_id} finished in {monotonic() - run.started:.1f}s, "
                        f"failed batches={run.failures}")
                    # Reuse the three sessions only after all lanes for this entity have finished.
                    start_next(run.gateways)
    except KeyboardInterrupt:
        gate.cancel()
        log("Stopping: waiting for active requests to save their results...", error=True)
        raise
    return total


def records(db):
    rows = db.execute("SELECT entity_id, image_id, prompt, generated, verified FROM batches "
                      "ORDER BY entity_id, image_id, prompt")
    for entity_id, image_id, prompt, generated, verified in rows:
        verdicts = {item["item_index"]: item for item in json.loads(verified or "[]")}
        for index, question in enumerate(json.loads(generated), start=1):
            verification = verdicts.get(index)
            yield {
                **question,
                "qa_id": f"{image_id}-{prompt}-{index:02d}",
                "entity_id": entity_id,
                "generation_prompt": prompt,
                "verification_prompt": TASKS[prompt][0],
                "verification": verification,
                "verified_reasoning_type": verification["reasoning_type"] if verification else None,
            }


def export(db, worker_dir):
    counts = Counter()

    def audit():
        for item in records(db):
            verification = item["verification"]
            counts[verification["verdict"] if verification is not None else "PENDING"] += 1
            yield json_text(item)

    write_lines(worker_dir / "audit.jsonl", audit())

    def passed():
        for item in records(db):
            if item["verification"] and item["verification"]["verdict"] == "PASS":
                yield json_text(item)

    path = worker_dir / "pass.jsonl"
    write_lines(path, passed())
    print(f"{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['PENDING']} pending verification")
    print(f"PASS export: {path}")


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be greater than zero")
    return result


def parser():
    cli = argparse.ArgumentParser(description="Generate SEA1000 QA with P1-P3 and optionally verify with P4-P6.")
    cli.add_argument("--data-dir", type=Path, help="SEA1000 snapshot directory containing data/")
    cli.add_argument("--revision", help="Use this Hugging Face revision")
    cli.add_argument("--out", type=Path, default=HERE / "runs")
    cli.add_argument("--seed", type=int, default=42)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="Export assignments without calling Vilao")
    assignment = argparse.ArgumentParser(add_help=False)
    workers = assignment.add_mutually_exclusive_group(required=True)
    for worker, name in enumerate(WORKER_NAMES, start=1):
        workers.add_argument(f"--{name.lower()}", dest="worker", action="store_const", const=worker,
                             help=f"Run assignment {worker} ({name})")
    workers.add_argument("--worker", type=positive, help="Select an assignment by number")
    commands.add_parser("backup", parents=[assignment], help="Create a portable snapshot, even during a run")
    commands.add_parser("export", parents=[assignment], help="Rebuild JSONL from a checkpoint without API calls")
    run = commands.add_parser("run", parents=[assignment], help="Generate questions for one worker's assignment")
    run.add_argument("--resume-from", type=Path, help="Merge a compatible SQLite backup before resuming")
    run.add_argument("--limit-entities", type=positive, help="Process the first N entities of this assignment")
    run.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True,
                     help="Skip entities complete for the requested mode (default). Disable to recheck input hashes.")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Run P1-P6, reusing questions from checkpoints")
    mode.add_argument("--generate-only", dest="verify", action="store_false", help="Run P1-P3 only (default)")
    run.set_defaults(verify=False)
    run.add_argument("--attempts", type=positive, default=3)
    run.add_argument("--timeout", type=positive, default=240, help="Connection and idle read timeout in seconds")
    run.add_argument("--concurrency", type=int, choices=range(1, MAX_CONCURRENCY + 1), default=MAX_CONCURRENCY,
                     help="Maximum parallel requests per worker across up to two entities (default: %(default)s)")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.data_dir and args.revision:
        cli.error("Choose either --data-dir or --revision")
    args.out = args.out.resolve()
    try:
        if args.command != "plan":
            worker_dir = args.out / f"worker-{args.worker:02d}"
            db_path = worker_dir / "checkpoint.sqlite3"
        if args.command == "backup":
            path, count = backup_checkpoint(worker_dir)
            print(f"Backup: {path} ({count} batches)")
            return 0
        if args.command == "export":
            with open_checkpoint(db_path, recover=True) as db, worker_lock(worker_dir):
                export(db, worker_dir)
            return 0
        if args.command == "run":
            api_key = os.environ.get("VILAO_API_KEY", "").strip()
            if not api_key or api_key == "YOUR_API_KEY":
                cli.error("Set VILAO_API_KEY in your environment before running")
        data = Sea1000(dataset_root(args.data_dir, args.revision))
        assignments = data.assignments(ENTITIES_PER_WORKER, args.seed)
        if args.command == "plan":
            path = args.out / "assignments.json"
            manifest = {"seed": args.seed, "workers": [
                {"worker": i, "entities": [{**data.entities[e], "image_ids": data.images[e]} for e in ids]}
                for i, ids in enumerate(assignments, start=1)
            ]}
            write_lines(path, [json.dumps(manifest, ensure_ascii=False, indent=2)])
            print(f"{len(data.entities)} entities, {len(data.locations)} images, {len(assignments)} workers in {path}")
            return 0
        if args.worker > len(assignments):
            cli.error(f"--worker must be between 1 and {len(assignments)}")
        assignment = assignments[args.worker - 1]
        entity_ids = assignment[:args.limit_entities]
        prompts = load_prompts()
        base_url = os.environ.get("VILAO_BASE_URL", VILAO_BASE_URL).rstrip("/")
        assigned_images = {entity_id: data.images[entity_id] for entity_id in assignment}
        settings = json_text([args.seed, assigned_images, base_url, GENERATOR, VERIFIER, TASKS,
                              sha256(json_text(prompts).encode("utf-8")).hexdigest()])
        worker_dir.mkdir(parents=True, exist_ok=True)
        with worker_lock(worker_dir), closing(sqlite3.connect(db_path)) as db:
            imported = init_database(db, settings, args.resume_from)
            if args.resume_from:
                log(f"Imported {imported} new or updated batches")
            saved, checked = db.execute("SELECT count(*), count(verified) FROM batches").fetchone()
            log(f"Checkpoint: {saved} generated batches, {saved - checked} awaiting verification")
            if args.skip_existing and saved:
                selected = len(entity_ids)
                entity_ids = pending_entities(db, entity_ids, assigned_images, verify=args.verify)
                log(f"Skipped {selected - len(entity_ids)}/{selected} complete entities; {len(entity_ids)} remaining")
                if not entity_ids:
                    export(db, worker_dir)
                    return 0
            kb = data.knowledge(entity_ids)
            concurrency = min(args.concurrency, len(entity_ids) * len(TASKS))
            gate = RequestGate(concurrency)
            try:
                with ExitStack() as stack:
                    groups = []
                    for _ in range(0, concurrency, len(TASKS)):
                        gateways = {}
                        for prompt in TASKS:
                            gateway = Gateway(base_url, api_key, args.timeout, args.attempts, gate)
                            gateways[prompt] = stack.enter_context(closing(gateway))
                        groups.append(gateways)
                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=concurrency))
                    # Unblock queued requests before the executor waits for the running ones.
                    stack.callback(gate.cancel)
                    log(f"Concurrency: up to {concurrency} requests across {len(groups)} entity slot(s)")
                    failures = process_entities(data, entity_ids, kb, db_path, groups, prompts, pool,
                                                verify=args.verify, gate=gate)
            finally:
                export(db, worker_dir)
        if failures:
            print(f"{failures} failed API batches. Rerun the same worker to resume.", file=sys.stderr)
        return int(bool(failures))
    except KeyboardInterrupt:
        log("Interrupted. Run the same worker to resume from saved batches.", error=True)
        return 130
    except (ValueError, OSError, GatewayError, sqlite3.Error) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
