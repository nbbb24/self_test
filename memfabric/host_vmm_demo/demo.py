#!/usr/bin/env python3
import argparse
import ctypes as C
import os
import re
import subprocess
import sys
from contextlib import ExitStack


U32, U64, PTR, SIZE = C.c_uint32, C.c_uint64, C.c_void_p, C.c_size_t
P = C.POINTER
POOL_BYTES = 2 << 20
VA_BYTES = 1 << 30
COPY_BYTES = 64 << 10
READ_PATTERN = bytes(range(256)) * (COPY_BYTES // 256)
WRITE_PATTERN = READ_PATTERN[::-1]


class MemProp(C.Structure):
    _fields_ = [("side", U32), ("devid", U32), ("module_id", U32),
                ("page_type", U32), ("mem_type", U32), ("reserved", U64)]


class Location(C.Structure):
    _fields_ = [("id", U32), ("side", U32)]


class Access(C.Structure):
    _fields_ = [("type", U32), ("location", Location), ("reserved", U32 * 2)]


class ShareAttr(C.Structure):
    _fields_ = [("enable", U32), ("reserved", U32 * 8)]


class DmaOffset(C.Structure):
    _fields_ = [("offset", U64), ("devid", U32)]


class DmaPhys(C.Structure):
    _fields_ = [("src", PTR), ("dst", PTR), ("length", U32), ("flag", C.c_uint8), ("priv", PTR)]


class DmaAddress(C.Union):
    _fields_ = [("offset", DmaOffset), ("physical", DmaPhys)]


class DmaDescriptor(C.Structure):
    _fields_ = [("address", DmaAddress), ("fixed_size", U32), ("virt_id", U32)]


class ApiError(RuntimeError):
    pass


def log(message):
    print(message, flush=True)


class Native:
    def __init__(self, role):
        self.role = role
        self.acl = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
        self.hal = C.CDLL("libascend_hal.so", mode=C.RTLD_GLOBAL)
        self.cleanup_failed = False

    def call(self, name, types, *args, optional=False, cleanup=False):
        library = self.acl if name.startswith("acl") else self.hal
        if name == "rtMemcpyAsyncWithoutCheckKind":
            library = C.CDLL("libruntime.so")
        symbol = getattr(library, name, None)
        if symbol is None:
            if optional:
                log(f"role={self.role} phase=optional interface={name} ret=unavailable")
                return None
            raise ApiError(f"role={self.role} interface={name} error=symbol_not_found")
        symbol.argtypes, symbol.restype = types, C.c_int
        ret = symbol(*args)
        phase = "cleanup" if cleanup else "optional" if optional else "call"
        log(f"role={self.role} phase={phase} interface={name} ret={ret}")
        if cleanup and ret != 0:
            self.cleanup_failed = True
        elif ret != 0 and not optional:
            raise ApiError(f"role={self.role} interface={name} ret={ret}")
        return ret


def check_idle(physical_id):
    status = subprocess.check_output(["npu-smi", "info"], text=True, errors="replace")
    match = re.search(
        rf"^\|\s*{physical_id}\s*(?:\|\s*)?(910B\w*|Ascend950\w*)\s*\|\s*OK\s*\|",
        status, re.MULTILINE,
    )
    if match is None or not re.search(rf"No running processes found in NPU {physical_id}\s*\|", status):
        raise RuntimeError(f"npu-smi does not report card {physical_id} as a healthy idle A2/A5")
    return match[1]


def query_access(api, address, logic_id, stage):
    for label, location in (("host", Location(0, 0)), ("device", Location(logic_id, 1))):
        flags = U64()
        api.call("halMemGetAccess", [PTR, P(Location), P(U64)], address, C.byref(location), C.byref(flags))
        log(f"role={api.role} stage={stage} location={label} access={flags.value:#x}")


def verify(actual, expected, direction, role):
    if actual != expected:
        wrong = sum(a != b for a, b in zip(actual, expected))
        raise RuntimeError(f"stage=verify direction={direction} role={role} wrong_bytes={wrong}")
    log(f"PASS direction={direction} verified_by={role} bytes={len(expected)}")


def checked_copy(api, cleanup, args, logic_id, mapping):
    device_import = args.child and args.target == "device"
    hbm = PTR()
    api.call("aclrtMalloc", [P(PTR), SIZE, U32], C.byref(hbm), COPY_BYTES, 0)
    cleanup.callback(api.call, "aclrtFree", [PTR], hbm, cleanup=True)
    result = C.create_string_buffer(COPY_BYTES)
    poison = C.create_string_buffer(WRITE_PATTERN)
    acl_sync = [PTR, SIZE, PTR, SIZE, U32]
    api.call("aclrtMemcpy", acl_sync, hbm, COPY_BYTES, poison, COPY_BYTES, 1)

    stream = PTR()
    if args.copy != "dma":
        api.call("aclrtCreateStream", [P(PTR)], C.byref(stream))
        cleanup.callback(api.call, "aclrtDestroyStream", [PTR], stream, cleanup=True)

    for direction, dst, src, host_kind in (("H2D", hbm, mapping, 1), ("D2H", mapping, hbm, 2)):
        log(f"role={api.role} stage=copy direction={direction} method={args.copy} bytes={COPY_BYTES}")
        if args.copy == "dma":
            descriptor = DmaDescriptor()
            descriptor.address.offset.devid = logic_id
            context = C.byref(descriptor)
            with ExitStack() as release:
                api.call("drvMemConvertAddr", [PTR, PTR, U32, P(DmaDescriptor)], src, dst, COPY_BYTES, context)
                release.callback(api.call, "drvMemDestroyAddr", [P(DmaDescriptor)], context, cleanup=True)
                physical = descriptor.address.physical
                log(f"role={api.role} stage=descriptor flag={physical.flag} len={physical.length} "
                    f"fixed_size={descriptor.fixed_size}")
                api.call("halMemcpySumbit", [P(DmaDescriptor), C.c_int], context, 0)
        else:
            raw = args.copy == "raw-d2d"
            kind = 3 if raw or device_import else host_kind
            name = "rtMemcpyAsyncWithoutCheckKind" if raw else "aclrtMemcpyAsync"
            api.call(name, [*acl_sync, PTR], dst, COPY_BYTES, src, COPY_BYTES, kind, stream)
            api.call("aclrtSynchronizeStream", [PTR], stream)
        if direction == "H2D":
            api.call("aclrtMemcpy", acl_sync, result, COPY_BYTES, hbm, COPY_BYTES, 2)
            verify(result.raw, READ_PATTERN, "H2D", api.role)
            api.call("aclrtMemcpy", acl_sync, hbm, COPY_BYTES, poison, COPY_BYTES, 1)


def run(args):
    role = "local" if args.local else "proxy" if args.child else "provider"
    api = Native(role)
    log(f"role={role} target={args.target} handle={args.handle} physical_device={args.device}")
    with ExitStack() as cleanup:
        api.call("aclInit", [C.c_char_p], None)
        cleanup.callback(api.call, "aclFinalize", [], cleanup=True)
        api.call("aclrtSetDevice", [C.c_int], 0)
        cleanup.callback(api.call, "aclrtResetDevice", [C.c_int], 0, cleanup=True)
        logic_id = U32()
        api.call("drvDeviceGetIndexByPhyId", [U32, P(U32)], args.device, C.byref(logic_id))
        if not args.child:
            connection = C.c_int64(-1)
            ret = api.call("aclrtGetDeviceInfo", [U32, C.c_int, P(C.c_int64)], 0, 408, C.byref(connection),
                           optional=True)
            if ret == 0:
                log(f"host_device_connection={connection.value} (0=PCIe 1=HCCS 2=UB)")

        handle_type = {"none": 0, "fabric": 1}[args.handle]
        blob = (C.c_uint8 * 128)()
        handle, mapping = PTR(), PTR()
        if args.child:
            blob[:] = bytes.fromhex(sys.stdin.readline())
            import_id = logic_id
            if args.target == "host":
                import_id = U32()
                api.call("halGetHostID", [P(U32)], C.byref(import_id))
            api.call("halMemImportFromShareableHandleV2", [U32, PTR, U32, P(PTR)],
                     handle_type, blob, import_id, C.byref(handle))
        else:
            # Host-side DDR with 2 MiB huge pages, matching the VMM offload pool configuration.
            api.call("halMemCreate", [P(PTR), SIZE, P(MemProp), U64],
                     C.byref(handle), POOL_BYTES, C.byref(MemProp(0, 0, 0, 1, 1)), 0)
        cleanup.callback(api.call, "halMemRelease", [PTR], handle, cleanup=True)
        api.call("halMemAddressReserve", [P(PTR), SIZE, SIZE, PTR, U64],
                 C.byref(mapping), VA_BYTES, 0, None, 0)
        cleanup.callback(api.call, "halMemAddressFree", [PTR], mapping, cleanup=True)
        api.call("halMemMap", [PTR, SIZE, SIZE, PTR, U64], mapping, POOL_BYTES, 0, handle, 0)
        cleanup.callback(api.call, "halMemUnmap", [PTR], mapping, cleanup=True)
        query_access(api, mapping, logic_id.value, "after_map")
        if args.grant_device and (args.local or args.child):
            access = Access(3, Location(logic_id.value, 1))
            api.call("halMemSetAccess", [PTR, SIZE, P(Access), SIZE], mapping, POOL_BYTES, C.byref(access), 1)
            query_access(api, mapping, logic_id.value, "after_grant")

        if not args.child and args.copy != "none":
            C.memmove(mapping, READ_PATTERN, COPY_BYTES)
        if args.local or args.child:
            if args.copy != "none":
                checked_copy(api, cleanup, args, logic_id.value, mapping)
        else:
            shared_id, server_id = U64(), U32()
            api.call("halMemExportToShareableHandleV2", [PTR, U32, U64, PTR], handle, handle_type, 0, blob)
            api.call("halMemTransShareableHandle", [U32, PTR, P(U32), P(U64)],
                     handle_type, blob, C.byref(server_id), C.byref(shared_id))
            api.call("halMemShareHandleSetAttribute", [U64, U32, ShareAttr], shared_id, 0, ShareAttr(1))
            command = [sys.executable, "-u", __file__, *sys.argv[1:], "--child", "--target", args.target,
                       "--handle", args.handle]
            child = subprocess.run(command, input=bytes(blob).hex() + "\n", text=True, timeout=45, check=False)
            if child.returncode:
                log(f"FAIL role=proxy exit={child.returncode}")
                return 1
        if not args.child and args.copy != "none":
            verify(C.string_at(mapping, COPY_BYTES), WRITE_PATTERN, "D2H", role)
    return 1 if api.cleanup_failed else 0


def main():
    parser = argparse.ArgumentParser(description="Probe A2/A5 Host VMM and report native API return codes.")
    parser.add_argument("--device", type=int, default=0, help="healthy idle physical NPU ID")
    parser.add_argument("--local", action="store_true", help="probe the allocator process without exporting")
    parser.add_argument("--target", choices=("auto", "host", "device"), default="auto")
    parser.add_argument("--handle", choices=("auto", "none", "fabric"), default="auto")
    parser.add_argument("--grant-device", action="store_true", help="explicitly call halMemSetAccess")
    parser.add_argument("--copy", choices=("none", "acl", "raw-d2d", "dma"), default="none")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if not args.child:
            chip = check_idle(args.device)
            log(f"chip={chip} physical_device={args.device}")
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device)
            if args.target == "auto":
                args.target = "device" if chip.startswith("Ascend950") else "host"
            if args.handle == "auto":
                args.handle = "fabric" if args.target == "device" else "none"
        ret = run(args)
        if ret == 0:
            log("PASS" if not args.child else "OK role=proxy")
        return ret
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as error:
        log(f"FAIL {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
