#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
import sys
import argparse
import ctypes
import hashlib
import json
import logging
import socket
import sys
import time
from pathlib import Path

import memfabric_hybrid as mf
from memfabric_hybrid import bm


def pattern(size, seed):
    block = bytes((index * 17 + seed) % 256 for index in range(256))
    return (block * ((size + 255) // 256))[:size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0)
    parser.add_argument("--world-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--head", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--memory", choices=("dram", "hbm"), required=True)
    parser.add_argument("--transport", choices=("rdma", "urma"), default="urma")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s rank={args.rank} %(levelname)s %(message)s")
    if args.rank >= args.world_size:
        parser.error("rank must be smaller than world size")
    if args.device < 0 or not 1 <= args.port <= 65524:
        parser.error("device must be nonnegative and port must be between 1 and 65524")
    connection = None
    reader = None
    if args.world_size == 2:
        if args.rank == 0:
            with socket.socket() as server:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                server.settimeout(60)
                server.bind((args.head, args.port + 1))
                server.listen(1)
                logging.info("CONTROL_READY port=%s", args.port + 1)
                connection, _ = server.accept()
        else:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                candidate = socket.socket()
                candidate.settimeout(2)
                if candidate.connect_ex((args.head, args.port + 1)) == 0:
                    connection = candidate
                    break
                candidate.close()
                time.sleep(0.1)
            if connection is None:
                raise TimeoutError(f"ERROR control connection failed: head={args.head} port={args.port + 1}")
        connection.settimeout(60)
        reader = connection.makefile("rb")

    def barrier(stage):
        if connection is not None:
            message = (stage + "\n").encode()
            connection.sendall(message)
            received = reader.readline()
            if received != message:
                raise RuntimeError(f"ERROR barrier mismatch: stage={stage} received={received!r}")

    def check(result, operation):
        if result != 0:
            raise RuntimeError(
                f"ERROR {operation}: rank={args.rank} device={args.device} memory={args.memory} "
                f"ret={result} detail={mf.get_last_err_msg()}"
            )

    rows = []

    def verify(buffer, expected, operation, size, initiator):
        actual = ctypes.string_at(ctypes.addressof(buffer), size)
        if actual != expected:
            wrong = next(index for index, (left, right) in enumerate(zip(actual, expected)) if left != right)
            raise RuntimeError(
                f"ERROR data mismatch: op={operation} size={size} initiator={initiator} "
                f"rank={args.rank} memory={args.memory} offset={wrong}"
            )
        row = {
            "operation": operation, "bytes": size, "initiator": initiator, "verifier": args.rank,
            "memory": args.memory, "transport": args.transport, "sha256": hashlib.sha256(actual).hexdigest(),
        }
        rows.append(row)
        logging.info("PASS %s", json.dumps(row, sort_keys=True))

    mf.set_log_level(1)
    check(mf.initialize(), "mf.initialize")
    bm_inited = False
    handle = None
    try:
        cfg = bm.BmConfig()
        cfg.auto_ranking = False
        cfg.rank_id = args.rank
        cfg.start_store = args.rank == 0
        cfg.set_nic(f"tcp://127.0.0.1:{args.port + 10 + args.rank}")
        check(bm.initialize(f"tcp://{args.head}:{args.port}", args.world_size, args.device, cfg), "bm.initialize")
        bm_inited = True
        sizes = {"local_dram_size": 1 << 30, "max_dram_size": 1 << 30}
        mem_type = bm.BmMemType.HOST
        if args.memory == "hbm":
            sizes = {"local_dram_size": 0, "max_dram_size": 0,
                     "local_hbm_size": 1 << 30, "max_hbm_size": 1 << 30}
            mem_type = bm.BmMemType.DEVICE
        data_op = bm.BmDataOpType.DEVICE_URMA if args.transport == "urma" else bm.BmDataOpType.DEVICE_RDMA
        handle = bm.create2(id=0, data_op_type=data_op, **sizes)
        check(handle.join(), "join")
        barrier("joined")
        own = handle.peer_rank_ptr(args.rank, mem_type)
        peer = handle.peer_rank_ptr(1 - args.rank, mem_type) if args.world_size == 2 else own
        if not own or not peer:
            raise RuntimeError(f"ERROR null pool address: rank={args.rank} own={own} peer={peer}")
        scratch = 8 << 20
        for size in (4096, 65536, 1048576, 4194304):
            expected = pattern(size, args.rank + 19)
            source = ctypes.create_string_buffer(expected, size)
            target = ctypes.create_string_buffer(size)
            zeros = ctypes.create_string_buffer(size)
            check(handle.copy_data(ctypes.addressof(source), own, size, bm.BmCopyType.H2G, 0), "local H2G")
            check(handle.copy_data(own, ctypes.addressof(target), size, bm.BmCopyType.G2H, 0), "local G2H")
            verify(target, expected, "LOCAL_H2G_G2H", size, args.rank)
            barrier(f"{size}/local")
            if args.world_size == 1:
                continue
            for initiator in (0, 1):
                for index, operation in enumerate(("H2G", "G2H", "G2G_PUSH", "G2G_PULL", "BATCH_H2G")):
                    seed = 41 + index * 13 + initiator * 23
                    local_data = pattern(size, seed + args.rank)
                    ctypes.memmove(ctypes.addressof(source), local_data, size)
                    ctypes.memset(ctypes.addressof(target), 0xA5, size)
                    check(handle.copy_data(ctypes.addressof(source), own, size, bm.BmCopyType.H2G, 0), "seed local")
                    check(handle.copy_data(
                        ctypes.addressof(zeros), own + scratch, size, bm.BmCopyType.H2G, 0,
                    ), "clear slot")
                    stage = f"{size}/{initiator}/{operation}"
                    barrier(stage + "/prepared")
                    if args.rank == initiator:
                        if operation == "H2G":
                            check(handle.copy_data(
                                ctypes.addressof(source), peer + scratch, size, bm.BmCopyType.H2G, 0,
                            ), stage)
                        elif operation == "G2H":
                            check(handle.copy_data(peer, ctypes.addressof(target), size, bm.BmCopyType.G2H, 0), stage)
                        elif operation == "G2G_PUSH":
                            check(handle.copy_data(
                                own, peer + scratch, size, bm.BmCopyType.G2G, 0,
                            ), stage)
                        elif operation == "G2G_PULL":
                            check(handle.copy_data(peer, own + scratch, size, bm.BmCopyType.G2G, 0), stage)
                        else:
                            step = size // 4
                            check(handle.copy_data_batch(
                                [ctypes.addressof(source) + offset for offset in range(0, size, step)],
                                [peer + scratch + offset for offset in range(0, size, step)],
                                [step] * 4, 4, bm.BmCopyType.H2G, 0,
                            ), stage)
                    barrier(stage + "/copied")
                    is_read = operation in ("G2H", "G2G_PULL")
                    verifier = initiator if is_read else 1 - initiator
                    owner = 1 - initiator if is_read else initiator
                    if args.rank == verifier:
                        if operation != "G2H":
                            check(handle.copy_data(
                                own + scratch, ctypes.addressof(target), size, bm.BmCopyType.G2H, 0,
                            ), stage + "/readback")
                        verify(target, pattern(size, seed + owner), operation, size, initiator)
                    barrier(stage + "/verified")
        barrier("all verified")
        check(handle.leave(), "leave")
        barrier("all left")
        handle.destroy()
        handle = None
        barrier("all destroyed")
    finally:
        if handle is not None:
            handle.destroy()
        if bm_inited:
            bm.uninitialize(0)
        mf.uninitialize()
    barrier("all uninitialized")
    if reader is not None:
        reader.close()
        connection.close()
    if "torch" in sys.modules or "torch_npu" in sys.modules:
        raise RuntimeError("ERROR standalone test unexpectedly imported torch or torch_npu")
    args.output.write_text(json.dumps({
        "rank": args.rank, "device": args.device, "memory": args.memory, "world_size": args.world_size,
        "module": mf.__file__, "transport": args.transport, "torch_imported": False,
        "checks": rows, "cleanup": "complete",
    }, indent=2) + "\n")
    logging.info("ALL_PASS checks=%s normal_cleanup=complete torch_imported=false", len(rows))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("ERROR BM functional test failed args=%s", sys.argv[1:])
        raise
