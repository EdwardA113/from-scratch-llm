"""MNN-Pocket-0.3B (Q4_1 GGUF) 本机实测探针。

用 llama.cpp 的 llama-server 起一个 OpenAI 兼容端点，跑一组"本地小活"任务，
记录每个任务的 prompt/completion token、耗时、tok/s 和原始输出，供人眼与云端对照。

用法：python -u scripts/mnn_pocket_probe.py [--threads 4] [--port 18080]
输出：evidence/mnn_pocket_probe.json
"""
import argparse
import json
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../projects/from-scratch-llm
ROOT = os.path.dirname(os.path.dirname(BASE))  # D:/HeyueWorkspace
BIN = os.path.join(ROOT, "tools", "llama.cpp-b12430", "llama-server.exe")
GGUF = os.path.join(ROOT, "external_models", "mnn_pocket", "MNN-Pocket-0.3B-Instruct-Q4_1.gguf")

TASKS = [
    {
        "id": "json_strict",
        "why": "自动化流水线最关键的能力：严格 JSON 输出",
        "system": "你是数据抽取程序，只输出 JSON，不要解释。",
        "user": "从这句话里抽字段，输出 {\"学科\":..,\"年级\":..,\"活动\":..}：\n"
                "三年级科学课上，老师带学生用放大镜观察蚂蚁的足部结构。",
        "max_tokens": 120,
    },
    {
        "id": "summarize_zh",
        "why": "长文本压缩：备课/纪要场景最常用",
        "system": "你是中文编辑，输出不超过 60 字。",
        "user": "把下面这段压成三句要点：\n"
                "小模型在端侧部署时，瓶颈通常不是参数量而是内存带宽。量化到 4bit 后权重体积缩小到"
                "四分之一，单 token 需要搬运的字节随之减少，于是解码速度提升。但量化会损失一部分"
                "数值精度，低比特下注意力层和输出层最敏感，需要量化感知训练来补偿。实测中 4bit"
                "量化在常识问答上掉分明显小于在数学推理上掉分。",
        "max_tokens": 200,
    },
    {
        "id": "translate_zh2en",
        "why": "读英文论文/写英文摘要的辅助",
        "system": "You are a translator. Output only the translation.",
        "user": "把这句话译成英文：\n" "跨文档污染是指训练样本里混入了其他文档的上下文，使模型学会在不该续写的地方续写。",
        "max_tokens": 120,
    },
    {
        "id": "extract_numbers",
        "why": "实验日志/表格摘要的数值核对",
        "system": "只输出要求的数字，不带单位，不要解释。",
        "user": "下面这段里有三个数字，按出现顺序输出，用逗号分隔：\n"
                "TS-b 跑了 16000 步，最终验证 loss 2.0882，权重范数 71306.5。",
        "max_tokens": 60,
    },
    {
        "id": "classify",
        "why": "打标签/分流类工作（邮件、消息、错题归类）",
        "system": "只输出一个标签词。",
        "user": "给这句话打标签，候选：[概念理解, 实验操作, 计算错误, 表达不清]\n"
                "学生说'植物白天呼吸晚上光合作用'。",
        "max_tokens": 20,
    },
    {
        "id": "know_limits",
        "why": "探测它自我认知与知识边界（0.3B 的诚实度）",
        "system": "回答要简短。",
        "user": "用一句话说明 TinyStories 数据集是用来做什么的。",
        "max_tokens": 120,
    },
    {
        "id": "multi_turn",
        "why": "桌宠/多轮对话可行性",
        "system": "你是桌面助手赫月，说话简短、口语化，一次不超过两句话。",
        "user": "我今天跑了两个实验，有点累。",
        "max_tokens": 120,
    },
]


def wait_ready(port, timeout=120):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.7)
    return False


def chat(port, system, user, max_tokens, temp=0.3):
    import urllib.request
    body = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    return d, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=18080)
    args = ap.parse_args()

    log = os.path.join(BASE, "logs", "mnn_pocket_server.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    lf = open(log, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [BIN, "-m", GGUF, "-t", str(args.threads), "-c", "4096", "--port", str(args.port),
         "-np", "1", "--no-webui"],
        stdout=lf, stderr=lf,
    )
    try:
        if not wait_ready(args.port):
            print("server 未就绪，看 logs/mnn_pocket_server.log", flush=True)
            return 1
        print(f"server ready, threads={args.threads}", flush=True)

        results = []
        for t in TASKS:
            d, dt = chat(args.port, t["system"], t["user"], t["max_tokens"])
            u = d.get("usage", {})
            pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
            txt = d["choices"][0]["message"]["content"].strip()
            tps = round(ct / dt, 2) if ct and dt else None
            results.append({
                "id": t["id"], "why": t["why"], "prompt_tokens": pt, "completion_tokens": ct,
                "wall_s": round(dt, 2), "tok_per_s": tps, "output": txt,
            })
            print(f"[{t['id']}] {dt:.2f}s in={pt} out={ct} {tps} t/s -> {txt[:160]!r}", flush=True)

        out = {
            "_config": {"model": "MNN-Pocket-0.3B-Instruct-Q4_1.gguf", "runtime": "llama.cpp b12430",
                        "threads": args.threads, "ctx": 4096, "temperature": 0.3,
                        "host": "i5-10210U 4C8T, 16.5GB, no GPU"},
            "tasks": results,
        }
        p = os.path.join(BASE, "evidence", "mnn_pocket_probe.json")
        json.dump(out, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("->", p)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        lf.close()


if __name__ == "__main__":
    sys.exit(main())
