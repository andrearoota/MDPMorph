"""Sample candidate MRs from local LLMs.

  python llm/generate.py --models 2B 4B 9B --prompts P1 P2 P3 --runs 1 2 3 4 5
  python llm/generate.py --models dev7B --prompts P1 --runs 0 --samples 2   # pipeline smoke test

One request per sample, seeded from (model, prompt, run, sample), so every candidate can be
regenerated on the same server and model file. Each sample is written to
data/candidates/<model>/<prompt>/run<r>/c<i>.py (extracted code, or nothing if none was found)
and c<i>.json (prompt hash, options, seed, model digest, raw reply, thinking trace, timing).
Existing samples are skipped, so an interrupted run resumes where it stopped.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common import DATA_DIR  # noqa: E402
from run_mr import CONFIG  # noqa: E402

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")
CANDIDATE_DIR = os.path.join(DATA_DIR, "candidates")
PARTS = {
    "P1": ["task", "cartpole_doc", "interface"],
    "P2": ["task", "cartpole_doc", "mdp", "interface"],
    "P3": ["task", "cartpole_doc", "mdp", "levels", "interface"],
}


def render_prompt(variant: str) -> str:
    texts = []
    for part in PARTS[variant]:
        with open(os.path.join(PROMPT_DIR, f"{part}.md"), encoding="utf-8") as f:
            text = f.read().strip()
        texts.append("## Environment documentation\n\n" + text if part == "cartpole_doc" else text)
    return "\n\n".join(texts) + "\n"


def sample_seed(model: str, prompt: str, run: int, i: int) -> int:
    return int(hashlib.sha256(f"{model}|{prompt}|{run}|{i}".encode()).hexdigest(), 16) % 2**31


THINK_RE = re.compile(r"<think>.*?</think>", re.S)
CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_code(content: str) -> str | None:
    """The last fenced code block after removing any inline <think> section."""
    blocks = CODE_RE.findall(THINK_RE.sub("", content))
    return blocks[-1].strip() + "\n" if blocks else None


class Ollama:
    def __init__(self, host: str):
        self.host = host.rstrip("/")

    def digest(self, model: str) -> str | None:
        for m in requests.get(f"{self.host}/api/tags", timeout=30).json().get("models", []):
            if m["name"] == model or m["model"] == model:
                return m["digest"]
        return None

    def chat(self, model, prompt, options, seed, think):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                "options": {**options, "seed": seed}}
        if think:
            body["think"] = True
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=3600)
        if r.status_code == 400 and think and "think" in r.text:  # model without thinking support
            body.pop("think")
            r = requests.post(f"{self.host}/api/chat", json=body, timeout=3600)
        r.raise_for_status()
        j = r.json()
        return {"content": j["message"].get("content") or "", "thinking": j["message"].get("thinking"),
                "done_reason": j.get("done_reason"), "prompt_tokens": j.get("prompt_eval_count"),
                "output_tokens": j.get("eval_count"), "server_seconds": (j.get("total_duration") or 0) / 1e9,
                "thinking_enabled": "think" in body}


class LlamaCpp:
    """llama-server (llama.cpp) through its OpenAI-compatible chat endpoint."""

    def __init__(self, host: str):
        self.host = host.rstrip("/")

    def digest(self, model: str) -> str | None:
        return None  # llama-server does not report a model digest

    def chat(self, model, prompt, options, seed, think):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "seed": seed,
                "temperature": options["temperature"], "top_p": options["top_p"], "top_k": options["top_k"],
                "max_tokens": options["num_predict"],
                "chat_template_kwargs": {"enable_thinking": bool(think)}}
        r = requests.post(f"{self.host}/v1/chat/completions", json=body, timeout=3600)
        r.raise_for_status()
        j = r.json()
        msg = j["choices"][0]["message"]
        # content is null when the reply is all reasoning (e.g. max_tokens reached while thinking)
        return {"content": msg.get("content") or "", "thinking": msg.get("reasoning_content"),
                "done_reason": j["choices"][0].get("finish_reason"),
                "prompt_tokens": j.get("usage", {}).get("prompt_tokens"),
                "output_tokens": j.get("usage", {}).get("completion_tokens"), "server_seconds": None,
                "thinking_enabled": bool(think)}


def write_sample(out_dir: str, i: int, code: str | None, meta: dict) -> None:
    """Write c<i>.py (or remove a stale one from an interrupted earlier attempt when this reply has
    no code), then c<i>.json last: the .json marks the sample as done, so the pair is consistent."""
    py_path = os.path.join(out_dir, f"c{i}.py")
    if code is not None:
        with open(py_path, "w", encoding="utf-8") as f:
            f.write(code)
    elif os.path.exists(py_path):
        os.remove(py_path)
    with open(os.path.join(out_dir, f"c{i}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def main():
    cfg = CONFIG["llm"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(cfg["models"]))
    parser.add_argument("--prompts", nargs="+", default=cfg["prompts"])
    parser.add_argument("--runs", nargs="+", type=int, default=list(range(1, cfg["runs"] + 1)))
    parser.add_argument("--samples", type=int, default=cfg["samples_per_run"])
    parser.add_argument("--out", default=CANDIDATE_DIR)
    args = parser.parse_args()

    client = {"ollama": Ollama, "llamacpp": LlamaCpp}[cfg["backend"]](cfg["host"])
    tags = {**cfg["models"], **cfg.get("dev_models", {})}
    os.makedirs(os.path.join(PROMPT_DIR, "rendered"), exist_ok=True)

    for label in args.models:
        tag = tags[label]
        digest = client.digest(tag)
        for variant in args.prompts:
            prompt = render_prompt(variant)
            with open(os.path.join(PROMPT_DIR, "rendered", f"{variant}.md"), "w", encoding="utf-8") as f:
                f.write(prompt)
            prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
            for run in args.runs:
                out_dir = os.path.join(args.out, label, variant, f"run{run}")
                os.makedirs(out_dir, exist_ok=True)
                for i in range(1, args.samples + 1):
                    meta_path = os.path.join(out_dir, f"c{i}.json")
                    if os.path.exists(meta_path):
                        continue
                    seed = sample_seed(label, variant, run, i)
                    t = time.time()
                    reply = client.chat(tag, prompt, cfg["options"], seed, cfg["think"])
                    code = extract_code(reply["content"])
                    meta = {"model": label, "tag": tag, "digest": digest, "prompt": variant,
                            "prompt_sha256_16": prompt_hash, "run": run, "sample": i, "seed": seed,
                            "options": cfg["options"], "backend": cfg["backend"],
                            "wall_seconds": round(time.time() - t, 2), "code_extracted": code is not None, **reply}
                    write_sample(out_dir, i, code, meta)
                    print(f"{label} {variant} run{run} c{i}: {meta['wall_seconds']:.0f}s, "
                          f"{reply['output_tokens']} tokens, code={'yes' if code else 'NO'} ({reply['done_reason']})",
                          flush=True)


if __name__ == "__main__":
    main()
