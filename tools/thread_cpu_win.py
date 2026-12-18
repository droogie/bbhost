# Windows twin of tools/thread_cpu.py (Linux).
# Every thread's CPU use in a running process, by name, over a window: no
# admin, no instrumentation (Windows: GetThreadTimes and GetThreadDescription).
# For comparing two ports' threads side by side.
#   python tools/thread_cpu_win.py <pid or exe name> [seconds=20] [delay=0]
# Prints each thread whose CPU was at least 0.5% of a core: kernel + user time
# over the window as a % of one core, and the user/kernel split. Threads with
# no name are listed by id and start address's module offset if it can be read.
import ctypes
import ctypes.wintypes as wt
import sys
import time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
TH32CS_SNAPTHREAD = 0x4
THREAD_QUERY_LIMITED_INFORMATION = 0x0800


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ThreadID", wt.DWORD), ("th32OwnerProcessID", wt.DWORD),
                ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long), ("dwFlags", wt.DWORD)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD), ("th32DefaultHeapID", ctypes.c_void_p),
                ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD), ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wt.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
k32.OpenThread.restype = wt.HANDLE
k32.GetThreadDescription.argtypes = [wt.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]


def find_pid(what):
    if what.isdigit():
        return int(what)
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    e = PROCESSENTRY32W()
    e.dwSize = ctypes.sizeof(e)
    found = []
    ok = k32.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        if e.szExeFile.lower() == what.lower():
            found.append(e.th32ProcessID)
        ok = k32.Process32NextW(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    if len(found) != 1:
        sys.exit(f"{what}: {len(found)} processes of that name; give the pid")
    return found[0]


def threads(pid):
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    e = THREADENTRY32()
    e.dwSize = ctypes.sizeof(e)
    out = []
    ok = k32.Thread32First(snap, ctypes.byref(e))
    while ok:
        if e.th32OwnerProcessID == pid:
            out.append(e.th32ThreadID)
        ok = k32.Thread32Next(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    return out


def sample(pid):
    res = {}
    for tid in threads(pid):
        h = k32.OpenThread(THREAD_QUERY_LIMITED_INFORMATION, False, tid)
        if not h:
            continue
        c, x, kt, ut = wt.FILETIME(), wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
        if k32.GetThreadTimes(h, ctypes.byref(c), ctypes.byref(x), ctypes.byref(kt), ctypes.byref(ut)):
            name = ctypes.c_wchar_p()
            nm = ""
            if k32.GetThreadDescription(h, ctypes.byref(name)) >= 0 and name.value:
                nm = name.value
                k32.LocalFree(name)
            f = lambda t: (t.dwHighDateTime << 32 | t.dwLowDateTime) / 1e7
            res[tid] = (nm, f(kt), f(ut))
        k32.CloseHandle(h)
    return res


def main():
    pid = find_pid(sys.argv[1])
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    delay = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    time.sleep(delay)
    a = sample(pid)
    t0 = time.perf_counter()
    time.sleep(secs)
    b = sample(pid)
    dt = time.perf_counter() - t0
    rows = []
    for tid, (nm, kt, ut) in b.items():
        if tid not in a:
            continue
        dk, du = kt - a[tid][1], ut - a[tid][2]
        rows.append((100.0 * (dk + du) / dt, 100.0 * du / dt, 100.0 * dk / dt, nm or f"tid {tid}", tid))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    print(f"pid {pid}: {len(b)} threads, {dt:.1f} s; all threads {total:.0f}% of a core")
    for pct, u, k, nm, tid in rows:
        if pct < 0.5:
            break
        print(f"  {pct:6.1f}%  (user {u:5.1f}, kernel {k:5.1f})  {nm}")


main()
