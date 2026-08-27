#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
两跳 SSH 上传本地文件到内网机。连接参数从环境变量读取（见 .env.example）。

用法：
    export $(grep -v '^#' .env | xargs)
    python remote_put.py <local_path> <remote_path>

依赖：paramiko
"""
import os, sys, paramiko

JUMPHOST = os.environ.get("RS_JUMPHOST", "")
JUMPPORT = int(os.environ.get("RS_JUMPPORT", "22"))
INNERHOST = os.environ.get("RS_INNERHOST", "")
INNERPORT = int(os.environ.get("RS_INNERPORT", "22"))
JUMPUSER = os.environ.get("RS_JUMPUSER", "root")
INNERUSER = os.environ.get("RS_INNERUSER", "root")

if len(sys.argv) < 3:
    raise SystemExit("用法: python remote_put.py <local> <remote>")

jt = paramiko.Transport((JUMPHOST, JUMPPORT))
jt.connect(username=JUMPUSER, password=os.environ["RS_JUMPPASS"])
chan = jt.open_channel("direct-tcpip", (INNERHOST, INNERPORT), ("127.0.0.1", 0))
it = paramiko.Transport(chan)
it.connect(username=INNERUSER, password=os.environ["RS_INNERPASS"])
sftp = paramiko.SFTPClient.from_transport(it)
local, remote = sys.argv[1], sys.argv[2]
sftp.put(local, remote)
print("PUT", local, "->", remote)
sftp.close()
it.close()
jt.close()
