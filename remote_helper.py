import os
import sys

import paramiko

HOST = "gpu-e9b88c.aiccloud.one"
PORT = 10305
USER = "root"
PASSWORD = os.environ["REMOTE_PASS"]



def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
    return c


def run(cmd):
    c = client()
    try:
        stdin, stdout, stderr = c.exec_command(cmd, timeout=1800)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        status = stdout.channel.recv_exit_status()
        if out:
            print(out, end="")
        if err:
            print("[stderr]", file=sys.stderr)
            print(err, end="", file=sys.stderr)
        return status
    finally:
        c.close()


def put(local, remote):
    c = client()
    try:
        sftp = c.open_sftp()
        sftp.put(local, remote)
        sftp.chmod(remote, 0o644)
        sftp.close()
    finally:
        c.close()


def get(remote, local):
    c = client()
    try:
        sftp = c.open_sftp()
        sftp.get(remote, local)
        sftp.close()
    finally:
        c.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "exec":
        raise SystemExit(run(sys.argv[2]))
    if mode == "put":
        put(sys.argv[2], sys.argv[3])
    elif mode == "get":
        get(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: remote_helper.py exec|put|get ...")
