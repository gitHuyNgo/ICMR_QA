from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, closing, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests

from checkpoint import backup_checkpoint, open_checkpoint, worker_lock
from generate import init_database, main, pending_entities, process_entities, records
from model import Gateway, GatewayError, GatewayRejected, RequestGate, TASKS, load_prompts


def response(body, media="application/json", status=200):
    result = requests.Response()
    result.status_code = status
    result.headers["Content-Type"] = media
    result.raw = BytesIO(body.encode())
    return result


class GatewayTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.gateway = stack.enter_context(closing(Gateway("http://localhost", "test", 2, 2, RequestGate(6))))
        stack.enter_context(redirect_stdout(StringIO()))
        self.errors = stack.enter_context(redirect_stderr(StringIO()))
        self.wait = stack.enter_context(patch.object(self.gateway.gate.stopped, "wait", return_value=False))
        self.post = stack.enter_context(patch.object(self.gateway.session, "post"))

    def ask(self):
        return self.gateway.ask("model", "high", "prompt", "image", lambda items: items, "img P3")

    def test_sse_ignores_reasoning_and_joins_only_answer_deltas(self):
        self.post.return_value = response(
            ': heartbeat\n\ndata: {"choices":[{"delta":{"reasoning_content":"not output"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"[{"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"}]"},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{}}\n\ndata: [DONE]\n\n', "text/event-stream; charset=utf-8")
        self.assertEqual(self.ask(), [{}])

    def test_retry_identifies_gateway_error_without_logging_sensitive_body(self):
        modes = []
        replies = iter([
            response('{"error":{"type":"server_error","code":"upstream_timeout","message":"secret"}}'),
            response('{"choices":[{"message":{"content":"[{}]"}}]}'),
        ])

        def send(url, **kwargs):
            modes.append(kwargs["json"]["stream"])
            return next(replies)

        self.post.side_effect = send
        self.assertEqual(self.ask(), [{}])
        self.assertEqual(modes, [True, False])
        self.assertIn("upstream_timeout", self.errors.getvalue())
        self.assertNotIn("secret", self.errors.getvalue())

    def test_bad_envelopes_have_distinct_diagnostics(self):
        self.gateway.attempts = 1
        for body, reason in [("", "Empty response body"), ("<html>secret", "Non-JSON"),
                             ('{"choices":[]}', "empty choices"), ('{"choices":[{}]}', "Missing chat message")]:
            with self.subTest(body=body):
                self.post.return_value = response(body)
                with self.assertRaisesRegex(GatewayError, reason) as caught:
                    self.ask()
                self.assertNotIn("secret", str(caught.exception))

    def test_non_streaming_endpoint_can_recover_without_changing_the_prompt(self):
        self.post.side_effect = [response('{"error":{"message":"stream not supported"}}', status=400),
                                 response('{"choices":[{"message":{"content":"[{}]"}}]}')]
        self.assertEqual(self.ask(), [{}])
        self.assertIn("Gateway rejected streaming", self.errors.getvalue())

    def test_truncated_output_is_never_saved_as_an_empty_batch(self):
        self.post.side_effect = [
            response('data: {"choices":[{"delta":{"content":"[]"}}]}\n\n', "text/event-stream"),
            response('{"choices":[{"message":{"content":"[]"},"finish_reason":"length"}]}'),
        ]
        with self.assertRaisesRegex(GatewayError, "finish_reason=length"):
            self.ask()
        self.assertIn("ended before completion", self.errors.getvalue())

    def test_interrupt_during_backoff_never_resends_request(self):
        self.post.return_value = response("", status=503)
        self.wait.return_value = True
        with self.assertRaises(CancelledError):
            self.ask()
        self.assertEqual(self.post.call_count, 1)

    def test_rate_limit_honors_retry_after_but_permission_error_stops(self):
        limited = response("", status=429)
        limited.headers["Retry-After"] = "5"
        self.post.side_effect = [limited, response("", status=403)]
        with patch("model.time.monotonic", return_value=0) as clock:
            self.wait.side_effect = lambda delay: setattr(clock, "return_value", delay)
            with self.assertRaisesRegex(GatewayRejected, "HTTP 403"):
                self.ask()
        self.wait.assert_called_once_with(5)
        self.assertEqual(self.gateway.gate.limit, 3)

    def test_concurrent_rate_limits_reduce_once_then_recover_gradually(self):
        gate = self.gateway.gate
        tickets = [gate.acquire() for _ in range(6)]
        for ticket in tickets:
            gate.release(ticket, success=False, status=429, delay=0)
        self.assertEqual(gate.limit, 3)
        for expected in (4, 5, 6, 6):
            for _ in range(6):
                gate.release(gate.acquire(), success=True, status=200, delay=0)
            self.assertEqual(gate.limit, expected)

    def test_consecutive_transient_errors_slow_the_whole_worker(self):
        self.gateway.attempts = 1
        self.post.side_effect = [response("", status=503) for _ in range(3)]
        for _ in range(3):
            with self.assertRaisesRegex(GatewayError, "HTTP 503"):
                self.ask()
        gate = self.gateway.gate
        self.assertEqual(gate.limit, 3)
        # Three occupied slots: a fourth request must not reach the provider before cancellation.
        tickets = [gate.acquire() for _ in range(3)]
        entering = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            def queued():
                entering.set()
                return self.ask()

            future = pool.submit(queued)
            self.assertTrue(entering.wait(3))
            gate.cancel()
            with self.assertRaises(CancelledError):
                future.result(timeout=3)
        for ticket in tickets:
            gate.release(ticket, success=True, status=200, delay=0)
        self.assertEqual(self.post.call_count, 3)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.worker = Path(stack.enter_context(TemporaryDirectory())) / "worker-01"
        self.worker.mkdir()
        self.source = stack.enter_context(closing(sqlite3.connect(self.worker / "checkpoint.sqlite3")))
        self.local = stack.enter_context(closing(sqlite3.connect(":memory:")))
        init_database(self.source, "assignment")
        init_database(self.local, "assignment")

    @staticmethod
    def add(db, image, verified=None, generated='[{"target":"a"}]'):
        db.execute("INSERT INTO batches VALUES ('e', ?, 'P1', 'hash', ?, ?)", (image, generated, verified))

    def test_live_backup_excludes_uncommitted_work_and_reopens_on_another_machine(self):
        with self.source:
            self.add(self.source, "a")
        self.add(self.source, "b")
        path, count = backup_checkpoint(self.worker)
        self.source.rollback()
        self.assertEqual(count, 1)
        init_database(self.local, "assignment", path)
        self.assertEqual([r["qa_id"] for r in records(self.local)], ["a-P1-01"])
        with open_checkpoint(path) as snapshot:
            self.assertEqual(snapshot.execute("PRAGMA integrity_check").fetchone(), ("ok",))

    def test_merge_only_fills_gaps_in_both_generation_and_verification(self):
        verdict = '[{"item_index":1,"reasoning_type":null,"verdict":"PASS"}]'
        with self.source, self.local:
            self.add(self.source, "a")
            self.add(self.source, "b", verdict)
            self.add(self.source, "c")
            self.add(self.local, "a", verdict)
            self.add(self.local, "b")
            self.add(self.local, "d")
        path, _ = backup_checkpoint(self.worker)
        self.assertEqual(init_database(self.local, "assignment", path), 2)
        self.assertEqual(init_database(self.local, "assignment", path), 0)
        self.assertEqual(self.local.execute("SELECT image_id, verified FROM batches ORDER BY image_id").fetchall(),
                         [("a", verdict), ("b", verdict), ("c", None), ("d", None)])

    def test_conflict_rolls_back_earlier_rows_and_keeps_local_answers(self):
        with self.source, self.local:
            self.add(self.source, "a")
            self.add(self.source, "b", generated='[{"target":"other"}]')
            self.add(self.local, "b")
        path, _ = backup_checkpoint(self.worker)
        with self.assertRaisesRegex(ValueError, "conflict"):
            init_database(self.local, "assignment", path)
        self.assertEqual([(r["qa_id"], r["target"]) for r in records(self.local)], [("b-P1-01", "a")])

    def test_wrong_worker_does_not_pin_settings_in_new_directory(self):
        path, _ = backup_checkpoint(self.worker)
        with closing(sqlite3.connect(":memory:")) as fresh:
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                init_database(fresh, "wrong assignment", path)
            init_database(fresh, "assignment", path)
            self.assertEqual(fresh.execute("SELECT value FROM settings").fetchone(), ("assignment",))

    def test_skip_requires_every_image_and_prompt_for_the_selected_mode(self):
        images = {"done": ["a"], "partial": ["b", "c"], "pending": ["d"], "new": ["e"]}
        with self.local:
            for entity, ids in images.items():
                for image in ids:
                    for prompt in TASKS:
                        if entity == "new" or (image, prompt) == ("c", "P3"):
                            continue
                        unchecked = (image, prompt) == ("d", "P2")
                        self.local.execute("INSERT INTO batches VALUES (?, ?, ?, 'hash', ?, ?)",
                                           (entity, image, prompt, '[{}]' if unchecked else '[]',
                                            None if unchecked else '[]'))
        selected = ["pending", "done", "new", "partial"]
        self.assertEqual(pending_entities(self.local, selected, images, verify=False), ["new", "partial"])
        self.assertEqual(pending_entities(self.local, selected, images, verify=True), ["pending", "new", "partial"])

    def test_second_writer_is_blocked_until_first_worker_exits(self):
        with worker_lock(self.worker):
            with self.assertRaisesRegex(ValueError, "Another process"):
                with worker_lock(self.worker):
                    self.fail("Concurrent worker acquired the same assignment")
        with worker_lock(self.worker), self.local:
            self.add(self.local, "resumed")
        self.assertEqual(next(records(self.local))["qa_id"], "resumed-P1-01")


class ParallelWorkerTests(unittest.TestCase):
    def test_six_parallel_requests_replace_only_finished_entity_and_resume(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        entities = ["A", "B", "C"]
        images = {e: [e + "1", e + "2"] for e in entities}
        data = SimpleNamespace(
            entities={e: {"entity_id": e, "entity_name": e} for e in entities},
            images=images, image=str.encode, assignments=lambda size, seed: [entities],
            knowledge=lambda ids: {e: [{"subpassage_id": "ref", "text": e}] for e in ids},
        )
        stack.enter_context(patch("generate.Sea1000", return_value=data))
        stack.enter_context(patch("generate.image_url", side_effect=bytes.decode))
        stack.enter_context(patch.dict(os.environ, VILAO_API_KEY="offline"))
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(redirect_stderr(StringIO()))
        headings = {text.splitlines()[0]: p for p, text in load_prompts().items()}
        db_path = root / "worker-01" / "checkpoint.sqlite3"
        first_six = Barrier(6, timeout=5)
        replacement = Event()
        calls = []
        lock = Lock()

        def send(session, url, **kwargs):
            text, image = kwargs["json"]["messages"][0]["content"]
            prompt = headings[text["text"].splitlines()[0]]
            image_id = image["image_url"]["url"]
            with lock:
                calls.append((image_id, prompt))
            if image_id in ("A1", "B1") and prompt in TASKS:
                first_six.wait()
            if (image_id, prompt) == ("A1", "P3"):
                self.assertTrue(replacement.wait(5), "C should start before A finishes")
            if image_id == "C1" and not replacement.is_set():
                with closing(sqlite3.connect(db_path)) as db:
                    count = db.execute("SELECT count(*) FROM batches WHERE entity_id='B' AND verified IS NOT NULL")
                    self.assertEqual(count.fetchone()[0], 6)
                replacement.set()
            if prompt in TASKS:
                item = dict(image_id=image_id, task=TASKS[prompt][4], knowledge_level=TASKS[prompt][5],
                            question="Name?", target=image_id + prompt, options={c: c for c in "ABCD"}, answer="A",
                            supporting_claims=[{"claim": "fact", "passage_ids": ["ref"]}], reasoning_type=None)
                if prompt == "P3":
                    item.update(reasoning_type="factual_reasoning", reasoning_steps=[{"step": "link"}])
            else:
                item = dict(item_index=1, independent_answer="A", verdict="PASS", reason="Supported",
                            failed_checks=[], evidence_scope="single_passage",
                            reasoning_type="factual_reasoning" if prompt == "P6" else None,
                            claim_sources=[{"claim_index": 1, "passage_ids": ["ref"]}])
            return response(json.dumps({"choices": [{"message": {"content": json.dumps([item])}}]}))

        stack.enter_context(patch.object(requests.Session, "post", send))
        argv = ["generate.py", "--data-dir", str(root), "--out", str(root), "run", "--huypham", "--verify"]
        with patch.object(sys, "argv", argv):
            self.assertEqual(main(), 0)
        self.assertCountEqual(calls[:6], [(i, p) for i in ("A1", "B1") for p in TASKS])
        self.assertCountEqual(calls, [(i, p) for ids in images.values() for i in ids for p in headings.values()])
        for ids in images.values():
            for p, (verify, *_) in TASKS.items():
                self.assertEqual([(i, q) for i, q in calls if i in ids and q in (p, verify)],
                                 [(i, q) for i in ids for q in (p, verify)])
        calls.clear()
        with patch.object(sys, "argv", argv + ["--concurrency", "3"]), \
                patch.object(data, "knowledge", side_effect=AssertionError("read completed KB")), \
                patch.object(data, "image", side_effect=AssertionError("read completed image")):
            self.assertEqual(main(), 0)
        self.assertEqual(calls, [])
        passed = (db_path.parent / "pass.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual({json.loads(row)["qa_id"] for row in passed},
                         {f"{i}-{p}-01" for ids in images.values() for i in ids for p in TASKS})


class ResumeTests(unittest.TestCase):
    def test_parallel_prompts_defer_only_dependent_images_and_reuse_targets(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(TemporaryDirectory())
        path = Path(directory) / "checkpoint.sqlite3"
        db = stack.enter_context(closing(sqlite3.connect(path)))
        init_database(db, "test")
        data = SimpleNamespace(entities={"e": {"entity_id": "e", "entity_name": "name"}},
                               images={"e": ["a", "b", "c"]}, image=lambda image_id: image_id.encode())
        prompts = {"P1": "{entity_name} {image_id} {kb} {num_generated}",
                   "P2": "{entity_name} {image_id} {kb} {num_questions} {used_targets}",
                   "P3": "{entity_name} {image_id} {kb} {num_questions} {used_targets}"}
        parallel = Barrier(3, timeout=3)
        calls = {prompt: [] for prompt in TASKS}

        def ask(model, effort, message, image, validate, label):
            image_id, prompt = label.split()
            if image_id == "a":
                parallel.wait()
            calls[prompt].append(image_id)
            if label == "b P3" and calls[prompt].count("b") == 1:
                raise GatewayError("bad response")
            if prompt != "P1":
                expected = [prompt + prev for prev in "abc"[:"abc".index(image_id)]]
                self.assertEqual(json.loads(message.split(" ", 4)[4]), expected)
            return [{"target": prompt + image_id}]

        gateways = {p: SimpleNamespace(ask=ask) for p in TASKS}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        stack.enter_context(patch("generate.image_url", return_value="data:image/png;base64,AA=="))
        errors = stack.enter_context(redirect_stderr(StringIO()))
        stack.enter_context(redirect_stdout(StringIO()))
        args = data, ["e"], {"e": []}, path, [gateways], prompts, pool
        self.assertEqual(process_entities(*args, verify=False, gate=RequestGate(3)), 1)
        self.assertEqual(calls, {"P1": list("abc"), "P2": list("abc"), "P3": list("ab")})
        self.assertIn("deferred 1", errors.getvalue())
        self.assertEqual(process_entities(*args, verify=False, gate=RequestGate(3)), 0)
        self.assertEqual(calls, {"P1": list("abc"), "P2": list("abc"), "P3": list("abbc")})
        self.assertEqual([r["target"] for r in records(db)], [p + image for image in "abc" for p in TASKS])
