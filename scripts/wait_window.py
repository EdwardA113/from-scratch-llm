# -*- coding: utf-8 -*-
"""Wait until a heavy-compute window is open, then run the given command.

Usage:
    python scripts/wait_window.py [--poll 60] [--dry] -- CMD [ARGS...]

Exit codes: 0 = command ran (propagates its own exit code), 3 = gave up waiting.

Rationale: 重负载只在"张老师上课时段"跑（他不在电脑前）。这个薄包装让长任务可以
提前登记、到点自动开跑，不必人肉守着窗口。窗口内一旦开跑就不再中断——那是用户
明确接受的（"越过窗口继续跑，前提是先告知"）。
"""
import argparse
import os
import subprocess
import sys
import time

CHK = r"D:/HeyueWorkspace/projects/little-life/check_compute_window.py"


def check():
    r = subprocess.run([sys.executable, CHK], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode == 0, (r.stdout or "").strip()


def winpath(p):
    """MSYS 路径（/c/...）转 Windows 原生路径；CreateProcess 不认 POSIX 形式。"""
    if len(p) > 3 and p[0] == "/" and p[2] == "/":
        cand = p[1] + ":" + p[2:]
        if os.path.exists(cand):
            return cand
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll", type=int, default=60, help="seconds between window checks")
    ap.add_argument("--dry", action="store_true", help="print window status and exit")
    ap.add_argument("--max-wait-min", type=int, default=720, help="give up after this many minutes")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("需要命令：wait_window.py -- python -u scripts/train.py ...")
    cmd[0] = winpath(cmd[0])

    ok, msg = check()
    if a.dry:
        print(msg, "| 命令:", " ".join(cmd))
        return 0

    waited = 0
    announced = None
    while not ok:
        if announced != msg:
            print(f"[wait_window] {msg}；等待中…", flush=True)
            announced = msg
        time.sleep(a.poll)
        waited += a.poll
        if waited > a.max_wait_min * 60:
            print(f"[wait_window] 等待超过 {a.max_wait_min} 分钟，放弃", flush=True)
            return 3
        ok, msg = check()
    print(f"[wait_window] {msg}；开跑：{' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"[wait_window] 结束 rc={rc}，用时 {time.time() - t0:.0f}s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
