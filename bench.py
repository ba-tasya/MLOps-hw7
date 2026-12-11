import json
import subprocess
import threading
import time
from pathlib import Path

import pandas as pd
import requests

SERVER = Path.home() / "llama.cpp/build/bin/llama-server"
MODELS = Path.home() / "models"
URL = "http://127.0.0.1:8080"
OUT = Path("results") / time.strftime("%Y-%m-%d_%H-%M-%S")
REPEATS = 3

ROWS = {
    "gpu_q4": ["-m", MODELS / "qwen2.5-3b-instruct-q4_k_m.gguf", "-ngl", "99"],
    "cpu_q4": ["-m", MODELS / "qwen2.5-3b-instruct-q4_k_m.gguf", "-ngl", "0"],
    "gpu_q8": ["-m", MODELS / "qwen2.5-3b-instruct-q8_0.gguf", "-ngl", "99"],
}
COMMON = ["-c", "18432", "-np", "3", "-kvu", "-t", "8", "-cram", "0", "--port", "8080"]

POINTS = {
    "base": (100, 128, 1),
    "long_input": (3000, 128, 1),
    "gen_512": (100, 512, 1),
    "concurrency_2": (100, 128, 2),
    "concurrency_3": (100, 128, 3),
}

SENTENCE = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "


def make_prompt(n_tokens, tag=""):
    text = tag
    while True:
        prompt = f"<|im_start|>user\n{text}\nRetell the text above.<|im_end|>\n<|im_start|>assistant\n"
        n = len(requests.post(f"{URL}/tokenize", json={"content": prompt}).json()["tokens"])
        if n >= n_tokens:
            return prompt, n
        text += SENTENCE


def ask(prompt, n_predict, cache_prompt=False):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
            "ignore_eos": True, "cache_prompt": cache_prompt, "stream": True}
    start = time.perf_counter()
    ttft = None
    with requests.post(f"{URL}/completion", json=body, stream=True) as r:
        for line in r.iter_lines():
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            if ttft is None:
                ttft = time.perf_counter() - start
            if chunk["stop"]:
                timings = chunk["timings"]
    e2e = time.perf_counter() - start
    n_out = timings["predicted_n"]
    return {
        "ttft_ms": ttft * 1000,
        "tpot_ms": (e2e - ttft) * 1000 / (n_out - 1),
        "e2e_ms": e2e * 1000,
        "out_tps": n_out / e2e,
        "n_out": n_out,
        "prompt_processed": timings["prompt_n"],
        "prompt_cached": timings["cache_n"],
    }


def ask_parallel(prompt, n_predict, concurrency):
    results = [None] * concurrency

    def worker(i):
        results[i] = ask(prompt, n_predict)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total_tps = sum(r["n_out"] for r in results) / (time.perf_counter() - start)
    return results, total_tps


def rss_mib(pid):
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024


def start_server(row):
    cmd = [str(x) for x in [SERVER, *ROWS[row], *COMMON]]
    server = subprocess.Popen(cmd, stdout=open(OUT / f"server_{row}.log", "w"), stderr=subprocess.STDOUT)
    while server.poll() is None:
        try:
            if requests.get(f"{URL}/health").status_code == 200:
                print(" ".join(cmd))
                with open(OUT / "commands.txt", "a") as f:
                    f.write(" ".join(cmd) + "\n")
                return server
        except requests.ConnectionError:
            pass
        time.sleep(1)
    raise RuntimeError(f"llama-server failed, see results/server_{row}.log")


def run_row(row):
    server = start_server(row)
    measurements, cache = [], []

    ask(make_prompt(100, "Warm-up. ")[0], 16)
    ask(make_prompt(3000, "Warm-up. ")[0], 16)

    for point, (n_in, n_predict, concurrency) in POINTS.items():
        prompt, n_in = make_prompt(n_in)
        for repeat in range(1, REPEATS + 1):
            results, total_tps = ask_parallel(prompt, n_predict, concurrency)
            rss = rss_mib(server.pid)
            for r in results:
                measurements.append({"row": row, "point": point, "repeat": repeat, "input_tokens": n_in,
                                     "concurrency": concurrency, "total_tps": total_tps, "rss_mib": rss, **r})
            print(row, point, repeat, round(results[0]["e2e_ms"]), "ms")

    prompt, n_in = make_prompt(3000, "Cache test. ")
    for repeat in range(1, REPEATS + 1):
        cache.append({"row": row, "repeat": repeat, "input_tokens": n_in, **ask(prompt, 128, cache_prompt=True)})

    server.terminate()
    server.wait()
    return measurements, cache


def p50(x):
    return x.quantile(0.5)


def p95(x):
    return x.quantile(0.95)


def main():
    OUT.mkdir(parents=True)
    measurements, cache = [], []
    for row in ROWS:
        m, c = run_row(row)
        measurements += m
        cache += c

    raw = pd.DataFrame(measurements)
    cache = pd.DataFrame(cache)
    raw.to_csv(OUT / "raw.csv", index=False)
    cache.to_csv(OUT / "prompt_cache.csv", index=False)

    summary = raw.groupby(["row", "point", "input_tokens", "n_out", "concurrency"], sort=False).agg(
        ttft_median=("ttft_ms", "median"), ttft_mean=("ttft_ms", "mean"),
        tpot_median=("tpot_ms", "median"), tpot_mean=("tpot_ms", "mean"),
        e2e_median=("e2e_ms", "median"), e2e_mean=("e2e_ms", "mean"),
        out_tps_median=("out_tps", "median"), out_tps_mean=("out_tps", "mean"),
        ttft_p50=("ttft_ms", p50), ttft_p95=("ttft_ms", p95),
        e2e_p50=("e2e_ms", p50), e2e_p95=("e2e_ms", p95),
        total_tps_median=("total_tps", "median"), total_tps_mean=("total_tps", "mean"),
        rss_mib=("rss_mib", "median"),
    ).round(1).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)

    cache_table = cache[["row", "repeat", "input_tokens", "prompt_processed", "prompt_cached", "ttft_ms", "e2e_ms"]]
    (OUT / "table.md").write_text(
        summary.to_markdown(index=False) + "\n\n" + cache_table.round(1).to_markdown(index=False) + "\n"
    )


if __name__ == "__main__":
    main()