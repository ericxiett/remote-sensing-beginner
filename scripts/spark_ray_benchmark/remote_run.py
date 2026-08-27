#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通过两跳 SSH（跳板机 -> 内网机）在远端执行命令。
所有连接参数从环境变量读取，避免把内网拓扑写进版本库。

用法：
    export $(grep -v '^#' .env | xargs)   # 由 .env.example 复制而来
    python remote_run.py "<command>" [timeout]

依赖：paramiko
"""
import os, sys, time, paramiko

JUMPHOST = os.environ.get("RS_JUMPHOST", "")
JUMPPORT = int(os.environ.get("RS_JUMPPORT", "22"))
INNERHOST = os.environ.get("RS_INNERHOST", "")
INNERPORT = int(os.environ.get("RS_INNERPORT", "22"))
JUMPUSER = os.environ.get("RS_JUMPUSER", "root")
INNERUSER = os.environ.get("RS_INNERUSER", "root")


def connect():
    if not (JUMPHOST and INNERHOST):
        raise SystemExit("缺少连接环境变量 RS_JUMPHOST / RS_INNERHOST，请参考 .env.example")
    jt = paramiko.Transport((JUMPHOST, JUMPPORT))
    jt.connect(username=JUMPUSER, password=os.environ["RS_JUMPPASS"])
    chan = jt.open_channel("direct-tcpip", (INNERHOST, INNERPORT), ("127.0.0.1", 0))
    it = paramiko.Transport(chan)
    it.connect(username=INNERUSER, password=os.environ["RS_INNERPASS"])
    return jt, it


def run(it, command, timeout=120):
    ch = it.open_session()
    ch.exec_command(command)
    out, err = b"", b""
    start = time.time()
    while True:
        if ch.recv_ready():
            out += ch.recv(65536)
        if ch.recv_stderr_ready():
            err += ch.recv_stderr(65536)
        if ch.exit_status_ready():
            while ch.recv_ready():
                out += ch.recv(65536)
            while ch.recv_stderr_ready():
                err += ch.recv_stderr(65536)
            break
        if timeout and time.time() - start > timeout:
            try:
                ch.close()
            except Exception:
                pass
            return out.decode(errors="replace"), "TIMEOUT", None
    return out.decode(errors="replace"), err.decode(errors="replace"), ch.exit_status


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('用法: python remote_run.py "<command>" [timeout]')
    cmd = sys.argv[1]
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    jt, it = connect()
    o, e, c = run(it, cmd, timeout=timeout)
    print("STDOUT:\n" + o)
    if e.strip():
        print("STDERR:\n" + e)
    print("EXIT:", c)
    it.close()
    jt.close()
