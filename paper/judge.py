"""Calls to an LLM judge (gpt-4o-mini by default), cached so that a rerun repeats no call.

The API key is read from the OPENAI_API_KEY environment variable by the OpenAI client. It is never written or printed.
Requests carry only prompt text: public web passages, model continuations and feature labels.
Every reply is stored in a cache file (one JSON line per reply, keyed by a hash of the request). With the released caches
the paper's judgements are reproduced with no network access at all.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import threading
import time

MODEL = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
MAX_NEW_CALLS = int(os.environ.get("JUDGE_MAX_CALLS", "400000"))   # a ceiling on uncached calls per run, as a spend guard


class Judge:
    def __init__(self, cache_path):
        self.path, self.cache, self.lock, self.new_calls = cache_path, {}, threading.Lock(), 0
        self.client = None
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                        self.cache[entry["k"]] = entry["v"]
                    except json.JSONDecodeError:
                        pass

    def _client(self):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(max_retries=6, timeout=60)
        return self.client

    def _store(self, key, value):
        with self.lock:
            self.cache[key] = value
            with open(self.path, "a") as f:
                f.write(json.dumps({"k": key, "v": value}) + "\n")

    def ask_json(self, system, user, max_tokens=300):
        """One call in JSON mode. Returns the parsed reply, or {} after repeated failure."""
        key = hashlib.sha256(json.dumps([MODEL, system, user, max_tokens]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        reply = {}
        for attempt in range(4):
            try:
                r = self._client().chat.completions.create(
                    model=MODEL, temperature=0, max_tokens=max_tokens, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                reply = json.loads(r.choices[0].message.content)
                break
            except Exception:
                time.sleep(2 + 3 * attempt)
        self._store(key, reply)
        return reply

    def ask_text(self, user, max_tokens=250):
        """One plain call with no system message. Returns the reply, or None after repeated failure or past the ceiling.
        Failures are not cached, so a rerun tries them again."""
        key = hashlib.sha256(json.dumps([MODEL, "text", user, max_tokens]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        with self.lock:
            if self.new_calls >= MAX_NEW_CALLS:
                return None
            self.new_calls += 1
        for attempt in range(4):
            try:
                r = self._client().chat.completions.create(model=MODEL, temperature=0, max_tokens=max_tokens,
                                                           messages=[{"role": "user", "content": user}])
                reply = r.choices[0].message.content or ""
                self._store(key, reply)
                return reply
            except Exception:
                time.sleep(2 + 3 * attempt)
        return None

    def many_json(self, items, workers=16):
        """items: (system, user[, max_tokens]) tuples. Replies in order."""
        with cf.ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda it: self.ask_json(*it), items))

    def many_text(self, prompts, workers=32, max_tokens=250):
        with cf.ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda p: self.ask_text(p, max_tokens), prompts))
