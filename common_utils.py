# -*- coding: utf-8 -*-
"""common_utils.py — MTH321 P3 Wave 1 公共工具.

职责:
  * UTF-8 控制台包装 (print 中文不炸, 逐行 flush) + 可选 Tee 到 console 存档
  * CSV / JSON 全精度输出 (repr 短往返, 不圆整)
  * 收敛阶估计 (逐对比值 + 最小二乘斜率) 与验收门
  * 统一画图风格 (Agg 后端, 英文标签避免字体坑)
"""
import io
import os
import sys
import json
import math

from config import BASE_DIR, RESULTS, FIGS, RAW_LOGS


class _Tee(object):
    """把 write/flush 同时送到多个流."""

    def __init__(self, streams):
        self._streams = streams

    def write(self, s):
        n = 0
        for st in self._streams:
            n = st.write(s)
        return n

    def flush(self):
        for st in self._streams:
            try:
                st.flush()
            except Exception:
                pass

    def close(self):
        pass


def setup_stdout(logpath=None):
    """把 sys.stdout/stderr 包成 UTF-8 逐行 flush; 若给 logpath 则同时 Tee 追加存档."""
    out = sys.stdout
    try:
        out = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    err = sys.stderr
    try:
        err = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    if logpath:
        log = open(logpath, "a", encoding="utf-8", buffering=1)
        sys.stdout = _Tee([out, log])
        sys.stderr = _Tee([err, log])
    else:
        sys.stdout = out
        sys.stderr = err


def ensure_dirs():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    os.makedirs(RAW_LOGS, exist_ok=True)


def remove_old(*paths):
    """重跑前删除旧输出 (坑4)."""
    for p in paths:
        if p is not None and os.path.exists(p):
            os.remove(p)


def fmt(v):
    """CSV 单元格格式: float 用 repr (全精度, 短往返), None 留空."""
    if v is None:
        return ""
    try:
        if hasattr(v, "item") and not isinstance(v, (str, bytes)):
            v = v.item()
    except Exception:
        pass
    if isinstance(v, float):
        return repr(float(v))
    return str(v)


def write_csv(path, header, rows):
    ensure_dirs()
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(fmt(v) for v in r) + "\n")
    return path


def write_json(path, obj):
    ensure_dirs()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path


def pair_orders(steps, errors):
    """逐对实测阶 p_i = ln(e_{i-1}/e_i)/ln(s_{i-1}/s_i); 首行为 None."""
    ps = [None]
    for i in range(1, len(errors)):
        ps.append(math.log(errors[i - 1] / errors[i]) / math.log(steps[i - 1] / steps[i]))
    return ps


def lsq_order(steps, errors):
    """log-log 最小二乘斜率."""
    lx = [math.log(s) for s in steps]
    ly = [math.log(e) for e in errors]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((a - mx) ** 2 for a in lx)
    sxy = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    return sxy / sxx


def order_gate(pairs, lsq, theory, tol=0.05):
    """验收门: LSQ 斜率与所有逐对阶都满足 |p - theory| < tol."""
    ok = abs(lsq - theory) < tol
    for p in pairs:
        if p is not None and not (abs(p - theory) < tol):
            ok = False
    return ok


def env_report():
    import platform
    import numpy
    import scipy
    return "Python %s | numpy %s | scipy %s | host %s" % (
        platform.python_version(), numpy.__version__, scipy.__version__, platform.node())


# ---- 画图 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.3,
    "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
})


def savefig(fig, name):
    ensure_dirs()
    path = os.path.join(FIGS, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
