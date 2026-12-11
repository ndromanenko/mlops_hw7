import json
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import hydra
import pandas as pd
import psutil
import requests
from hydra.core.hydra_config import HydraConfig

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
log = logging.getLogger(__name__)


@contextmanager
def llama_server(cfg, out_dir):
    url = f"http://{cfg.server.host}:{cfg.server.port}"
    cmd = ["llama-server", "-m", os.path.expanduser(cfg.stack.model), "--host", cfg.server.host,
           "--port", str(cfg.server.port), *map(str, cfg.server.args), *map(str, cfg.stack.args),
           "--slot-save-path", str(out_dir)]
    with open(out_dir / "server.log", "w") as f, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT) as proc:
        while True:
            try:
                if requests.get(url + "/health").ok:
                    break
            except requests.ConnectionError:
                time.sleep(0.5)
        try:
            yield url, proc.pid
        finally:
            proc.terminate()


def build_prompt(url, cfg, name, n_in):
    tok = lambda text: requests.post(url + "/tokenize", json={"content": text, "parse_special": True}).json()["tokens"]
    pre, suf = tok(cfg.template.prefix), tok(cfg.template.suffix)
    return pre + tok(Path(f"prompts/{name}.txt").read_text())[: n_in - len(pre) - len(suf)] + suf


def request(url, tokens, n_out, sampling, cache_prompt=False, slot=-1):
    payload = {"prompt": tokens, "n_predict": n_out, "stream": True, "cache_prompt": cache_prompt, "id_slot": slot, **sampling}
    t0, ttft = time.perf_counter(), None
    with requests.post(url + "/completion", json=payload, stream=True) as r:
        for line in r.iter_lines():
            if line.startswith(b"data: "):
                ev = json.loads(line[6:])
                if ev.get("stop"):
                    break
                ttft = ttft or time.perf_counter() - t0
    e2e, n = time.perf_counter() - t0, ev["tokens_predicted"]
    return {"ttft_s": ttft, "tpot_s": (e2e - ttft) / (n - 1), "e2e_s": e2e, "out_tps": n / e2e,
            "n_in": ev["tokens_evaluated"], "n_out": n, "cache_n": ev["timings"]["cache_n"], "stop_type": ev["stop_type"]}


def run_group(url, pid, tokens, n_out, conc, sampling, **kw):
    proc, peak, t0 = psutil.Process(pid), 0, time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        futures = [ex.submit(request, url, tokens, n_out, sampling, **kw) for _ in range(conc)]
        while not all(f.done() for f in futures):
            peak = max(peak, proc.memory_info().rss)
            time.sleep(0.05)
    res, wall = [f.result() for f in futures], time.perf_counter() - t0
    agg_tps = sum(r["n_out"] for r in res) / wall
    return [{**r, "request_idx": i, "agg_tps": agg_tps, "peak_rss_mb": peak / 2**20} for i, r in enumerate(res)]


def aggregate(results=Path("results")):
    """results/*/requests.csv -> summary.csv (mean/median per point), cache.csv, memory.csv"""
    df = pd.concat([pd.read_csv(p) for p in sorted(results.glob("*/requests.csv"))])
    df["ttft_ms"], df["tpot_ms"] = df.ttft_s * 1e3, df.tpot_s * 1e3
    is_cache = df.experiment.str.startswith("cache")
    main_, cache = df[~is_cache], df[is_cache]

    g = main_.groupby(["stack", "experiment"], sort=False)
    summary = g[["ttft_ms", "tpot_ms", "e2e_s", "out_tps", "agg_tps"]].agg(["mean", "median"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.assign(e2e_p50_s=g.e2e_s.quantile(0.5), e2e_p95_s=g.e2e_s.quantile(0.95),
                             n_in=g.n_in.first(), n_out=g.n_out.first(), conc=g.conc.first(), requests=g.size())
    summary.round(2).to_csv(results / "summary.csv")

    c = cache.groupby(["stack", "experiment"], sort=False)[["ttft_ms", "tpot_ms", "e2e_s", "cache_n"]].agg(["mean", "median"])
    c.columns = ["_".join(col) for col in c.columns]
    c.round(2).to_csv(results / "cache.csv")

    mem = main_[main_.experiment.isin(["baseline", "long_input"])].pivot_table(
        index="stack", columns="experiment", values="peak_rss_mb", aggfunc=["median", "max"])
    mem.columns = [f"peak_rss_mb_{e}_{a}" for a, e in mem.columns]
    mem.round(0).to_csv(results / "memory.csv")


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg):
    out, rows = Path(HydraConfig.get().runtime.output_dir), []

    def run(name, e, rep, conc, label=None, **kw):
        label = label or name
        res = run_group(url, pid, prompts[name], e.n_out, conc, cfg.sampling, **kw)
        rows.extend({"experiment": label, "repeat": rep, "n_in_target": e.n_in, "n_out_target": e.n_out, "conc": conc, **r} for r in res)
        log.info("%s rep %d: ttft=%.0fms tpot=%.1fms e2e=%.2fs", label, rep, res[0]["ttft_s"] * 1e3, res[0]["tpot_s"] * 1e3, res[0]["e2e_s"])

    with llama_server(cfg, out) as (url, pid):
        prompts = {k: build_prompt(url, cfg, e.prompt, e.n_in) for k, e in {**cfg.experiments, "cache": cfg.cache}.items()}
        for _ in range(cfg.warmup):
            request(url, prompts["baseline"], 16, cfg.sampling)

        for rep in range(cfg.repeats):
            for name, e in cfg.experiments.items():
                run(name, e, rep, e.conc)

        for rnd in range(cfg.cache.rounds):
            requests.post(url + "/slots/0?action=erase").raise_for_status()
            for i in range(1, cfg.cache.requests + 1):
                run("cache", cfg.cache, rnd, 1, label=f"cache_{i}", cache_prompt=True, slot=0)

    pd.DataFrame(rows).assign(stack=cfg.stack.name).to_csv(out / "requests.csv", index=False)
    aggregate()


if __name__ == "__main__":
    main()
