# Samples one thread's instruction pointer in a running process on Windows and
# says which functions it was in: a sampling profiler for one thread, with no
# admin and no instrumentation (SuspendThread, GetThreadContext, ResumeThread;
# llvm-symbolizer on the exe's own debug information afterwards).
#   python tools/thread_sample_win.py <pid or exe name> <thread name> [seconds=20] [hz=2000] [depth=0]
# Prints the functions by share of the samples (self: where the instruction
# pointer was), and with depth > 0 the callers too, from frame-pointer-free
# stacks read by the return addresses found in the stack's first `depth` *
# 64 qwords (an estimate: a return address left on the stack by an earlier
# call counts as well).
# Needs llvm-symbolizer on PATH (MSYS2 UCRT64: /ucrt64/bin) and an exe built
# with -g (RelWithDebInfo). The thread is stopped for a few microseconds at
# each sample: at 2 kHz under 1% of its time.
import collections
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)

TH32CS_SNAPPROCESS, TH32CS_SNAPTHREAD = 0x2, 0x4
THREAD_ALL = 0x0002 | 0x0008 | 0x0040 | 0x0800 | 0x0010  # suspend/resume, get context, query, query limited
PROCESS_QUERY = 0x0400 | 0x0010


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD), ("th32DefaultHeapID", ctypes.c_void_p),
                ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD), ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wt.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ThreadID", wt.DWORD), ("th32OwnerProcessID", wt.DWORD),
                ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long), ("dwFlags", wt.DWORD)]


# x64 CONTEXT: 1232 bytes, 16-aligned; ContextFlags at 0x30, Rsp at 0x98, Rip at 0xF8.
CONTEXT_SIZE, CONTEXT_FLAGS_OFF, RSP_OFF, RIP_OFF = 1232, 0x30, 0x98, 0xF8
CONTEXT_CONTROL = 0x100001
CONTEXT_FULL = 0x10000B


def find_pid(arg):
    if arg.isdigit():
        return int(arg)
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    e = PROCESSENTRY32W()
    e.dwSize = ctypes.sizeof(e)
    ok = k32.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        if e.szExeFile.lower() == arg.lower():
            k32.CloseHandle(snap)
            return e.th32ProcessID
        ok = k32.Process32NextW(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    sys.exit(f"no process {arg}")


def thread_name(h):
    k32.GetThreadDescription.argtypes = [wt.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]
    p = ctypes.c_wchar_p()
    if k32.GetThreadDescription(h, ctypes.byref(p)) >= 0 and p.value:
        s = p.value
        k32.LocalFree(p)
        return s
    return ""


def find_thread(pid, name):
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    e = THREADENTRY32()
    e.dwSize = ctypes.sizeof(e)
    ok = k32.Thread32First(snap, ctypes.byref(e))
    found = None
    while ok:
        if e.th32OwnerProcessID == pid:
            h = k32.OpenThread(THREAD_ALL, False, e.th32ThreadID)
            if h:
                if thread_name(h) == name and not found:
                    found = h
                else:
                    k32.CloseHandle(h)
        ok = k32.Thread32Next(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    return found


def exe_module(pid):
    hp = k32.OpenProcess(PROCESS_QUERY, False, pid)
    mods = (ctypes.c_void_p * 1024)()
    need = wt.DWORD()
    psapi.EnumProcessModulesEx(hp, mods, ctypes.sizeof(mods), ctypes.byref(need), 3)
    name = ctypes.create_unicode_buffer(1024)
    psapi.GetModuleFileNameExW(hp, ctypes.c_void_p(mods[0]), name, 1024)

    class MODINFO(ctypes.Structure):
        _fields_ = [("base", ctypes.c_void_p), ("size", wt.DWORD), ("entry", ctypes.c_void_p)]

    mi = MODINFO()
    psapi.GetModuleInformation(hp, ctypes.c_void_p(mods[0]), ctypes.byref(mi), ctypes.sizeof(mi))
    return hp, name.value, mi.base, mi.size


def image_base(path):
    with open(path, "rb") as f:
        d = f.read(4096)
    pe = int.from_bytes(d[0x3C:0x40], "little")
    return int.from_bytes(d[pe + 24 + 24:pe + 24 + 32], "little")  # PE32+: ImageBase at optional header + 24


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__ if __doc__ else "usage: thread_sample_win.py <pid|exe> <thread> [secs] [hz] [depth]")
    pid = find_pid(sys.argv[1])
    tname = sys.argv[2]
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    hz = float(sys.argv[4]) if len(sys.argv) > 4 else 2000.0
    depth = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    h = find_thread(pid, tname)
    if not h:
        sys.exit(f"no thread named {tname} in {pid}")
    hp, path, base, size = exe_module(pid)
    lo, hi = base, base + size
    buf = ctypes.create_string_buffer(CONTEXT_SIZE + 16)
    addr = (ctypes.addressof(buf) + 15) & ~15
    ctx = (ctypes.c_char * CONTEXT_SIZE).from_address(addr)
    stack = (ctypes.c_uint64 * (64 * max(depth, 1)))()
    got = ctypes.c_size_t()
    selfc = collections.Counter()
    stacks = []  # each sample's return addresses, by offset
    firsts = []  # each sample's instruction pointer and first three return addresses found
    n = outside = 0
    period = 1.0 / hz
    end = time.perf_counter() + secs
    nxt = time.perf_counter()
    while time.perf_counter() < end:
        if k32.SuspendThread(h) != 0xFFFFFFFF:
            ctypes.memmove(addr + CONTEXT_FLAGS_OFF, ctypes.byref(wt.DWORD(CONTEXT_CONTROL)), 4)
            if k32.GetThreadContext(h, ctypes.c_void_p(addr)):
                rip = int.from_bytes(bytes(ctx[RIP_OFF:RIP_OFF + 8]), "little")
                rsp = int.from_bytes(bytes(ctx[RSP_OFF:RSP_OFF + 8]), "little")
                frames = []
                if depth and k32.ReadProcessMemory(hp, ctypes.c_void_p(rsp), stack, ctypes.sizeof(stack), ctypes.byref(got)):
                    frames = [v for v in stack[: got.value // 8] if lo <= v < hi]
                k32.ResumeThread(h)
                n += 1
                if lo <= rip < hi:
                    selfc[rip - base] += 1
                    if depth:
                        stacks.append(frozenset(f - base for f in frames) | {rip - base})
                        firsts.append((rip - base, tuple(f - base for f in frames[:3])))
                else:
                    outside += 1
            else:
                k32.ResumeThread(h)
        nxt += period
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    if not n:
        sys.exit("no samples")
    ib = image_base(path)
    # BBHOST_SAMPLE_LINES=<file>: each sample's place by source line (inlined frames resolved: the innermost
    # function's file:line), counted, for reading a big function's hot lines.
    out_lines = os.environ.get("BBHOST_SAMPLE_LINES")
    if out_lines:
        hot = sorted(selfc.items(), key=lambda kv: -kv[1])
        q = subprocess.run(["llvm-symbolizer", "--obj=" + path, "--functions=short", "--inlines", "--demangle", "--relativenames"],
                           input="\n".join(hex(ib + a) for a, _ in hot), capture_output=True, text=True)
        per_line = collections.Counter()
        for (a, c), blk in zip(hot, q.stdout.strip().split("\n\n")):
            ls = blk.strip().split("\n")
            # innermost: the first pair (function, file:line); then its inliners
            chain = [f"{ls[k]} {ls[k + 1].rsplit(':', 1)[0]}" for k in range(0, len(ls) - 1, 2)]
            per_line[" <- ".join(chain[:3])[:300]] += c
        # Code without line information (a library built without -g) by the exe's symbol table instead.
        nm = subprocess.run(["llvm-nm", "--numeric-sort", "--demangle", path], capture_output=True, text=True).stdout.split("\n")
        table = []
        for row in nm:
            parts = row.split(" ", 2)
            if len(parts) == 3 and parts[1].lower() == "t":
                try:
                    table.append((int(parts[0], 16), parts[2]))
                except ValueError:
                    pass
        import bisect
        keys = [t[0] for t in table]
        for (a, c), blk in zip(hot, q.stdout.strip().split("\n\n")):
            if not blk.strip().startswith("??"):
                continue
            k = bisect.bisect_right(keys, ib + a) - 1
            name = table[k][1] if k >= 0 else "?"
            per_line[f"(no lines) {name[:200]}"] += c
            per_line["?? ??:0"] -= c
        with open(out_lines, "w", encoding="utf-8") as f:
            for key, c in per_line.most_common(400):
                f.write(f"{100.0 * c / n:5.2f}%  {key}\n")
    addrs = sorted(set(selfc).union(*stacks).union(*(set(f) for _, f in firsts)) if stacks else set(selfc))
    sym = {}
    p = subprocess.run(["llvm-symbolizer", "--obj=" + path, "--functions=linkage", "--no-inlines", "--demangle"],
                       input="\n".join(hex(ib + a) for a in addrs), capture_output=True, text=True)
    blocks = p.stdout.strip().split("\n\n")
    for a, b in zip(addrs, blocks):
        lines = b.strip().split("\n")
        fn = lines[0] if lines else "?"
        sym[a] = fn[:150]
    by = collections.Counter()
    for a, c in selfc.items():
        by[sym.get(a, "?")] += c
    print(f"{tname} in {pid}: {n} samples over {secs:.0f} s, {outside} outside the exe ({100.0 * outside / n:.1f}%: the driver, the system)")
    print("self:")
    for fn, c in by.most_common(45):
        print(f"  {100.0 * c / n:5.1f}%  {fn}")
    if depth:
        inc = collections.Counter()
        for st in stacks:
            for fn in {sym.get(a, "?") for a in st}:
                inc[fn] += 1
        # The hottest functions' callers: the first return addresses on the stack that are in another function.
        print("callers of the hottest (the first return address in another function, of the first three):")
        for fn, c in by.most_common(14):
            cc = collections.Counter()
            for rip, fr in firsts:
                if sym.get(rip) != fn:
                    continue
                for f in fr:
                    if sym.get(f, "?") != fn:
                        cc[sym.get(f, "?")[:90]] += 1
                        break
            print(f"  {fn[:70]}  <-  " + "; ".join(f"{100.0 * k / max(1, c):.0f}% {name}" for name, k in cc.most_common(3)))
        print("on the stack (inclusive, estimated):")
        for fn, c in inc.most_common(45):
            print(f"  {100.0 * c / n:5.1f}%  {fn}")


if __name__ == "__main__":
    main()
