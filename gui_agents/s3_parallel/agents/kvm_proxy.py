"""Bridge-bound loopback TCP proxy.

Run as a subprocess from `KVMImageManager` to forward a host loopback port
into a clone VM that lives on its own per-clone Linux bridge. The proxy
binds its upstream socket to the bridge with SO_BINDTODEVICE so traffic
goes out the right interface even though virbr0 owns the route to the
clone's IP.

Why we need it: clones wake up at the source's in-memory IP/MAC. Kernel
routing for 192.168.122.0/24 points at virbr0 (the source's bridge) — so
a plain `connect(192.168.122.198:5000)` from the host would reach the
SOURCE, not the clone. SO_BINDTODEVICE pins the outbound socket onto
vbr-<hash>, where the clone is the only VM listening at that IP/MAC.

Usage:
    python -m gui_agents.s3_parallel.agents.kvm_proxy \\
        --bridge vbr-abc12345 --port 28001 --target 192.168.122.198:5000

Stays in foreground; supervisor (KVMImageManager) reaps it on shutdown
via the recorded pid.
"""
from __future__ import annotations

import argparse
import select
import socket
import sys

SO_BINDTODEVICE = 25  # asm-generic/socket.h


def serve(bridge: str, port: int, target_host: str, target_port: int) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(64)
    print(
        f"[kvm_proxy] 127.0.0.1:{port} -> {target_host}:{target_port} via {bridge}",
        flush=True,
    )

    pairs: dict = {}

    def close_pair(a, b):
        for s in (a, b):
            pairs.pop(s, None)
            try:
                s.close()
            except OSError:
                pass

    while True:
        rlist = [listener] + list(pairs.keys())
        try:
            r, _, _ = select.select(rlist, [], [])
        except (KeyboardInterrupt, InterruptedError):
            break
        for s in r:
            if s is listener:
                client, _addr = listener.accept()
                upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    upstream.setsockopt(
                        socket.SOL_SOCKET, SO_BINDTODEVICE, bridge.encode()
                    )
                except PermissionError as e:
                    print(f"[kvm_proxy] bindtodevice denied: {e}", flush=True)
                    client.close()
                    upstream.close()
                    continue
                try:
                    upstream.connect((target_host, target_port))
                except OSError as e:
                    print(
                        f"[kvm_proxy] upstream connect {target_host}:{target_port}: {e}",
                        flush=True,
                    )
                    client.close()
                    upstream.close()
                    continue
                pairs[client] = upstream
                pairs[upstream] = client
            else:
                peer = pairs.get(s)
                if peer is None:
                    try:
                        s.close()
                    except OSError:
                        pass
                    continue
                try:
                    data = s.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    close_pair(s, peer)
                    continue
                try:
                    peer.sendall(data)
                except OSError:
                    close_pair(s, peer)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bridge", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--target", required=True, help="HOST:PORT")
    args = p.parse_args(argv)

    host, port = args.target.split(":")
    serve(args.bridge, args.port, host, int(port))
    return 0


if __name__ == "__main__":
    sys.exit(main())
