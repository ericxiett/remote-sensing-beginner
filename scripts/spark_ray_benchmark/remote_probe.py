#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
两跳 SSH 探测内网机环境（OS / CPU / 内存 / 磁盘 / Java / Spark / Ray 版本）。
连接参数从环境变量读取（见 .env.example）。

用法：
    export $(grep -v '^#' .env | xargs)
    python remote_probe.py

依赖：paramiko
"""
import os, paramiko

jumphost = os.environ.get("RS_JUMPHOST", "")
jumpport = int(os.environ.get("RS_JUMPPORT", "22"))
innerhost = os.environ.get("RS_INNERHOST", "")
innerport = int(os.environ.get("RS_INNERPORT", "22"))
jumpuser = os.environ.get("RS_JUMPUSER", "root")
inneruser = os.environ.get("RS_INNERUSER", "root")
jumppass = os.environ["RS_JUMPPASS"]
innerpass = os.environ["RS_INNERPASS"]


def connect_transport(host, port, user, pwd):
    t = paramiko.Transport((host, port))
    t.connect(username=user, password=pwd)
    return t


print(">> connecting jump host ...")
jt = connect_transport(jumphost, jumpport, jumpuser, jumppass)
print(">> jump ok, opening direct-tcpip to inner ...")
chan = jt.open_channel("direct-tcpip", (innerhost, innerport), ("127.0.0.1", 0))
it = paramiko.Transport(chan)
it.connect(username=inneruser, password=innerpass)
print(">> inner ok, running inventory ...\n")

cmd = "; ".join([
    "echo OS; uname -a",
    "echo CPU; nproc",
    "echo MEM; free -h 2>/dev/null | head -2",
    "echo DISK; df -h / | tail -1",
    "echo JAVA; java -version 2>&1 | head -2",
    "echo SPARK; which spark-submit pyspark 2>/dev/null",
    "echo RAY; python3 -c \"import ray; print(ray.__version__)\" 2>&1 | head -1",
    "echo PYSPARK; python3 -c \"import pyspark; print(pyspark.__version__)\" 2>&1 | head -1",
    "echo PY; which python3; python3 --version",
    "echo PIP; which pip3 pip 2>/dev/null",
    "echo DONE",
])


def run(transport, command):
    ch = transport.open_session()
    ch.exec_command(command)
    out, err = b"", b""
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
    return out.decode(errors="replace"), err.decode(errors="replace")


out, err = run(it, cmd)
print(out)
if err.strip():
    print("STDERR:\n" + err)
it.close()
jt.close()
print("\n>> probe finished.")
