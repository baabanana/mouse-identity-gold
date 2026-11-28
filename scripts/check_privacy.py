#!/usr/bin/env python3
"""Generic privacy check for git-tracked files (and their names).

通用的隐私检查：扫描被 git 跟踪的文件（内容和文件名），发现下面这些就失败：
- 私有网段 IPv4（10/8、172.16/12、192.168/16、100.64/10 运营商级 NAT）；文档专用网段（RFC 5737）不算；
- 个人绝对路径（macOS / Linux 用户主目录下的路径，用户名是 me / user / you / runner 这类占位的除外）；
- 邮箱地址（noreply 之类的除外）；
- 私钥、云服务密钥 / 令牌形状的字符串。
另外可以用环境变量 PRIVACY_DENYLIST 指向一个本地文件（每行一个正则，不进 git），扫描额外的内部名称。

    python3 scripts/check_privacy.py [文件 ...]     # 不给文件时扫描 git ls-files
"""

from __future__ import annotations

import ipaddress
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_USERS = {"me", "user", "you", "runner", "someone", "username", "name", "example", "<user>", "<name>"}
# noreply 地址和 RFC 2606 保留的域名（example.*、*.invalid、*.test、*.example）不算个人邮箱
ALLOWED_EMAIL = re.compile(r"(noreply|no-reply|example\.(com|org|net)$|\.(invalid|test|example)$|@users\.noreply\.github\.com$)", re.I)
IPV4 = re.compile(r"(?<![\d.])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\d.])")
DOC_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]
# 10/8, 172.16/12, 192.168/16, 100.64/10 (written as integers so this file does not match its own rules)
PRIVATE_NETS = [ipaddress.ip_network((a << 24 | b << 16, bits)) for a, b, bits in ((10, 0, 8), (172, 16, 12), (192, 168, 16), (100, 64, 10))]
HOME = re.compile(r"/(?:Users|home)/([A-Za-z0-9._<>-]+)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
SECRETS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bxox[abp]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"(?i)\b(aws_secret_access_key|secret_access_key|account_id)\s*[:=]\s*['\"]?[A-Za-z0-9/+]{16,}"),
]
SKIP_SUFFIX = (".lock",)          # uv.lock：四段式的包版本号会被当成 IP
SKIP_NAMES = {"check_privacy.py"}  # 本文件里的规则本身


def is_private_ip(text: str) -> bool:
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return False
    if any(ip in n for n in DOC_NETS):
        return False
    return any(ip in n for n in PRIVATE_NETS)


def scan_text(text: str, extra: list[re.Pattern]) -> list[str]:
    hits = []
    for n, line in enumerate(text.splitlines(), start=1):
        for m in IPV4.finditer(line):
            if is_private_ip(m.group(1)):
                hits.append(f"{n}: private IP {m.group(1)}")
        for m in HOME.finditer(line):
            if m.group(1).lower() not in PLACEHOLDER_USERS:
                hits.append(f"{n}: personal path {m.group(0)}")
        for m in EMAIL.finditer(line):
            if not ALLOWED_EMAIL.search(m.group(0)):
                hits.append(f"{n}: email {m.group(0)}")
        for p in SECRETS + extra:
            if p.search(line):
                hits.append(f"{n}: matches {p.pattern!r}")
    return hits


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode().split("\0") if p]


def load_extra() -> list[re.Pattern]:
    path = os.environ.get("PRIVACY_DENYLIST")
    if not path:
        return []
    pats = []
    for line in Path(path).expanduser().read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            pats.append(re.compile(line, re.I))
    return pats


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    files = [Path(a) for a in args] if args else tracked_files()
    extra = load_extra()
    total = 0
    for f in files:
        if not f.is_file() or f.name in SKIP_NAMES or f.name.endswith(SKIP_SUFFIX):
            continue
        rel = f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else str(f)
        hits = [f"file name: {h.split(': ', 1)[1]}" for h in scan_text(rel, extra)]
        data = f.read_bytes()
        if b"\0" in data[:4096]:
            text = "\n".join(s.decode("ascii") for s in re.findall(rb"[ -~]{6,}", data))
        else:
            text = data.decode("utf-8", errors="replace")
        hits += scan_text(text, extra)
        for h in hits:
            print(f"{rel}:{h}")
        total += len(hits)
    print(f"privacy check: {len(files)} files, {total} findings", file=sys.stderr)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
