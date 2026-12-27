import base64
from concurrent.futures import CancelledError
from io import BytesIO
import json
import re
import sys
from threading import Condition, Event, Lock
import time

from PIL import Image
import requests

from sea1000 import HERE


TASKS = {
    "P1": ("P4", "medium", "num_generated", 5, "image_recognition", None),
    "P2": ("P5", "medium", "num_questions", 5, "cultural_knowledge", "recall"),
    "P3": ("P6", "high", "num_questions", 6, "cultural_knowledge", "reasoning"),
}
GENERATOR = "vgpt/gpt-6.2-sol"
VERIFIER = "chib/deepseek-v4.1-flash"
REASONING_TYPES = ("factual_reasoning", "cultural_interpretation")
LETTERS = "ABCD"
VARIABLE = re.compile(r"\{([a-z_]+)\}")
FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class InvalidResponse(ValueError):
    pass


class GatewayError(RuntimeError):
    pass


class GatewayRejected(GatewayError):
    pass


_log_lock = Lock()


def log(message, *, error=False):
    with _log_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr if error else sys.stdout, flush=True)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render(template, **variables):
    needed = set(VARIABLE.findall(template))
    if needed != variables.keys():
        raise ValueError(f"Prompt variables differ: expected {sorted(needed)}, got {sorted(variables)}")
    return VARIABLE.sub(lambda match: str(variables[match[1]]), template)


def load_prompts():
    return {f"P{i}": (HERE / "prompts" / f"P{i}.txt").read_text(encoding="utf-8")
            for i in range(1, 7)}


def image_url(image):
    with Image.open(BytesIO(image)) as decoded:
        mime_type = decoded.get_format_mimetype()
    if mime_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise ValueError(f"Unsupported image type {mime_type}")
    return f"data:{mime_type};base64," + base64.b64encode(image).decode("ascii")


def object_array(content):
    if not isinstance(content, str):
        raise InvalidResponse("Missing response text")
    content = content.strip()
    fenced = FENCED_JSON.fullmatch(content)
    try:
        items = json.loads(fenced[1] if fenced else content)
    except ValueError as exc:
        raise InvalidResponse("Invalid JSON") from exc
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise InvalidResponse("Expected a JSON array of objects")
    return items


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_generation(items, prompt, image_id):
    _, _, _, limit, task, level = TASKS[prompt]
    if len(items) > limit:
        raise InvalidResponse(f"{prompt} returned more than {limit} questions")
    for index, item in enumerate(items, start=1):
        options, claims = item.get("options"), item.get("supporting_claims")
        if (item.get("image_id") != image_id or item.get("task") != task
                or "knowledge_level" not in item or item["knowledge_level"] != level
                or not nonempty_text(item.get("question")) or not nonempty_text(item.get("target"))
                or not isinstance(options, dict) or set(options) != set(LETTERS)
                or not all(map(nonempty_text, options.values())) or item.get("answer") not in list(LETTERS)
                or not isinstance(claims, list) or not claims):
            raise InvalidResponse(f"Invalid {prompt} question at index {index}")
        for claim in claims:
            if (not isinstance(claim, dict) or not nonempty_text(claim.get("claim"))
                    or not isinstance(claim.get("passage_ids"), list) or not claim["passage_ids"]
                    or not all(map(nonempty_text, claim["passage_ids"]))):
                raise InvalidResponse(f"Invalid {prompt} claim in question {index}")
        if prompt == "P3":
            steps = item.get("reasoning_steps")
            if item.get("reasoning_type") not in REASONING_TYPES or not isinstance(steps, list):
                raise InvalidResponse(f"Missing P3 reasoning in question {index}")
        elif "reasoning_type" not in item or item["reasoning_type"] is not None:
            raise InvalidResponse(f"Invalid {prompt} reasoning_type in question {index}")
    return items


def validate_verification(items, questions, prompt, sources):
    indexed = {}
    for item in items:
        index = item.get("item_index")
        if type(index) is not int or not 1 <= index <= len(questions) or index in indexed:
            raise InvalidResponse("Invalid or duplicate verifier item_index")
        indexed[index] = item
        verdict, checks = item.get("verdict"), item.get("failed_checks")
        scope, reasoning_type = item.get("evidence_scope"), item.get("reasoning_type")
        claim_sources = item.get("claim_sources")
        if (verdict not in ("PASS", "FAIL") or not isinstance(checks, list)
                or (verdict == "PASS") != (not checks) or not nonempty_text(item.get("reason"))
                or scope not in ("single_passage", "multi_passage", "invalid")
                or not isinstance(claim_sources, list)
                or "independent_answer" not in item or "reasoning_type" not in item):
            raise InvalidResponse(f"Invalid verifier verdict for item {index}")
        if prompt == "P6":
            types = REASONING_TYPES if verdict == "PASS" else (*REASONING_TYPES, "insufficient_reasoning")
            if reasoning_type not in types:
                raise InvalidResponse(f"Invalid verifier reasoning_type for item {index}")
        elif reasoning_type is not None:
            raise InvalidResponse(f"Invalid verifier reasoning_type for item {index}")

        source_sets = {}
        claim_count = len(questions[index - 1]["supporting_claims"])
        for claim in claim_sources:
            if not isinstance(claim, dict):
                raise InvalidResponse(f"Invalid claim_sources for item {index}")
            claim_index, ids = claim.get("claim_index"), claim.get("passage_ids")
            if (type(claim_index) is not int or not 1 <= claim_index <= claim_count
                    or claim_index in source_sets or not isinstance(ids, list)
                    or any(not nonempty_text(value) for value in ids)):
                raise InvalidResponse(f"Invalid claim_sources for item {index}")
            source_sets[claim_index] = set(ids)

        if verdict == "PASS":
            if (len(source_sets) != claim_count or any(not ids or ids - sources for ids in source_sets.values())
                    or not nonempty_text(item["independent_answer"])):
                raise InvalidResponse(f"Incomplete or unknown PASS evidence for item {index}")
            evidence_scope = "single_passage" if set.intersection(*source_sets.values()) else "multi_passage"
            if scope != evidence_scope:
                raise InvalidResponse(f"PASS evidence_scope disagrees with claim_sources for item {index}")

    if len(indexed) != len(questions):
        raise InvalidResponse(f"Verifier returned {len(indexed)} of {len(questions)} decisions")
    return [indexed[i] for i in range(1, len(questions) + 1)]


def _tag(value):
    # Only log short metadata tokens, never response bodies, prompts or credentials.
    if isinstance(value, (str, int)) and re.fullmatch(r"(?!sk-)[a-zA-Z0-9_.:/-]{1,80}", str(value), re.I):
        return str(value)
    return "unknown"


def _choice(raw):
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise InvalidResponse("Non-JSON gateway response") from exc
    if not isinstance(payload, dict):
        raise InvalidResponse("Expected a chat completion object")
    if payload.get("error"):
        error = payload["error"]
        if isinstance(error, dict):
            raise InvalidResponse(f"API error type={_tag(error.get('type'))} code={_tag(error.get('code'))}")
        raise InvalidResponse("API error without a code")
    choices = payload.get("choices")
    if choices == [] and "usage" in payload:
        return None  # Optional usage-only event at the end of a stream.
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise InvalidResponse("Missing or empty choices")
    choice = choices[0]
    reason = choice.get("finish_reason")
    if reason not in (None, "stop"):
        raise InvalidResponse(f"Incomplete completion: finish_reason={_tag(reason)}")
    return choice


def _stream_text(lines):
    parts = []
    finished = False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            finished = True
            break
        choice = _choice(data)
        if choice is None:
            continue
        delta = choice.get("delta")
        if delta is None and choice.get("finish_reason") == "stop":
            finished = True
            continue
        if not isinstance(delta, dict):
            raise InvalidResponse("Missing chat delta")
        text = delta.get("content")
        if text is not None:
            if not isinstance(text, str):
                raise InvalidResponse("Invalid chat delta content")
            parts.append(text)
        if choice.get("finish_reason") == "stop":
            finished = True
    if not finished:
        raise InvalidResponse("Chat stream ended before completion")
    return "".join(parts)


def _completion(response):
    media = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
    if media == "text/event-stream":
        text = _stream_text(response.iter_lines())
    else:
        raw = response.content.lstrip()
        if not raw:
            raise InvalidResponse("Empty response body")
        if raw.startswith((b"data:", b":")):
            text = _stream_text(raw.splitlines())
        else:
            choice = _choice(raw)
            message = choice.get("message") if choice is not None else None
            if not isinstance(message, dict):
                raise InvalidResponse("Missing chat message")
            text = message.get("content")
    if not nonempty_text(text):
        raise InvalidResponse("Missing or empty chat content")
    return text


class RequestGate:
    """Share capacity and gateway backoff across generation, verification and retries."""

    def __init__(self, maximum):
        self.maximum = self.limit = maximum
        self.stopped = Event()
        self._ready = Condition()
        self._active = self._generation = 0
        self._successes = self._errors = 0
        self._resume_at = 0.0

    def cancel(self):
        with self._ready:
            self.stopped.set()
            self._ready.notify_all()

    def acquire(self):
        with self._ready:
            while not self.stopped.is_set():
                delay = self._resume_at - time.monotonic()
                if delay <= 0 and self._active < self.limit:
                    self._active += 1
                    return self._generation
                self._ready.wait(delay if delay > 0 else None)
            raise CancelledError()

    def release(self, generation, *, success, status, delay):
        with self._ready:
            self._active -= 1
            if status == 429:
                self._resume_at = max(self._resume_at, time.monotonic() + delay)
            # Don't halve the limit repeatedly for requests from the same overloaded burst.
            if generation == self._generation:
                self._successes = self._successes + 1 if success else 0
                self._errors = 0 if success else self._errors + 1
                limit = self.limit
                if status == 429 or self._errors >= 3:
                    limit = max(1, limit // 2)
                elif self._successes >= 6:
                    limit = min(self.maximum, limit + 1)
                if limit != self.limit:
                    log(f"Request concurrency: {self.limit} -> {limit}", error=limit < self.limit)
                    self.limit = limit
                    self._generation += 1
                    self._successes = self._errors = 0
            self._ready.notify_all()


class Gateway:
    def __init__(self, base_url, api_key, timeout, attempts, gate):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.gate = gate
        self.timeout = timeout
        self.attempts = attempts
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})

    def close(self):
        self.session.close()

    def ask(self, model, effort, prompt, image, validate, label):
        body = {
            "model": model,
            "reasoning_effort": effort,
            "stream": effort == "high",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image}},
            ]}],
        }
        for attempt in range(1, self.attempts + 1):
            delay = min(2 ** (attempt - 1), 30)
            prefix = f"{label} attempt={attempt}/{self.attempts} stream={body['stream']}"
            metadata = ""
            status = None
            success = False
            generation = self.gate.acquire()
            try:
                log(f"{prefix} requesting")
                start = time.monotonic()
                with self.session.post(self.url, json=body, timeout=self.timeout, stream=True) as response:
                    status = response.status_code
                    media = response.headers.get("Content-Type", "").partition(";")[0]
                    metadata = f" HTTP {status} type={_tag(media)}"
                    if "X-Request-Id" in response.headers:
                        metadata += f" request_id={_tag(response.headers['X-Request-Id'])}"
                    if status in (408, 429) or status >= 500:
                        suggested = response.headers.get("Retry-After", "")
                        if suggested.isdecimal():
                            delay = max(delay, min(int(suggested), 120))
                        raise InvalidResponse("Temporary gateway error")
                    if not response.ok:
                        if (status in (400, 422) and body["stream"]
                                and re.search(rb"\bstream(?:ing)?\b", response.content, re.I)):
                            body["stream"] = False
                            raise InvalidResponse("Gateway rejected streaming")
                        raise GatewayRejected(f"{prefix}{metadata} rejected after {time.monotonic() - start:.1f}s")
                    try:
                        content = _completion(response)
                    except InvalidResponse:
                        # A proxy may buffer or drop one transport. Keep the model and inputs unchanged.
                        body["stream"] = not body["stream"]
                        raise
                result = validate(object_array(content))
                success = True
                log(f"{prefix} response in {time.monotonic() - start:.1f}s")
                return result
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
                    requests.exceptions.ContentDecodingError, InvalidResponse) as exc:
                detail = str(exc) if isinstance(exc, InvalidResponse) else type(exc).__name__
                failure = f"{prefix}{metadata} after {time.monotonic() - start:.1f}s: {detail}"
                if attempt == self.attempts:
                    raise GatewayError(failure) from exc
                log(f"{failure}; retry in {delay}s", error=True)
            finally:
                self.gate.release(generation, success=success, status=status, delay=delay)
            if self.gate.stopped.wait(delay):
                raise CancelledError()
