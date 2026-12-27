import hashlib
import json
from pathlib import Path
from typing import Protocol

class LLMClient(Protocol):
    def complete(self, prompt: str) -> str: ...

class DiskCachedLLM:
    def __init__(self, backend: LLMClient, model: str, cache_dir: str = ".llm_cache"):
        self.backend = backend
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, prompt: str) -> str:
        key = hashlib.sha256(f"{self.model}::{prompt}".encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        
        if cache_file.exists():
            return json.loads(cache_file.read_text())["response"]
        
        resp = self.backend.complete(prompt)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"prompt": prompt, "response": resp}), encoding="utf-8")
        tmp.replace(cache_file)
        
        return json.loads(cache_file.read_text(encoding="utf-8"))["response"]

class FakeLLM:
    def __init__(self, responses: dict[str, str] | None = None, default: str = '{"facts": []}'):
        self.responses = responses or {}
        self.default = default
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        
        for substr, resp in self.responses.items():
            if substr in prompt:
                return resp
        
        return self.default



from openai import OpenAI

class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def complete(self, prompt: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return r.choices[0].message.content or ""