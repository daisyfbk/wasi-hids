import re
from typing import Any, Dict, List, Optional, Tuple


rights_id_map: Dict[Tuple[str, ...], int] = {}
_next_id = 0


def rights_id(rights: List[str]) -> int:
    """Map a set of rights to a stable integer id, assigning new ids as needed."""
    global _next_id
    key = tuple(sorted(r.strip() for r in rights))

    if key not in rights_id_map:
        rights_id_map[key] = _next_id
        _next_id += 1

    return rights_id_map[key]


class RegexPatterns:
    """Centralized regex pattern definitions for parsing execution traces."""

    # Result wrapper patterns
    PREFIX = re.compile(r"^\s*result=\s*")
    OK = re.compile(r"^Ok\((.*)\)\s*$")
    ERR = re.compile(r"^Err\(Error\s*\{\s*inner:\s*([A-Za-z0-9_]+)\s*\}\)\s*$")

    # Payload type patterns
    UNIT = re.compile(r"^\(\)\s*$")
    DT = re.compile(r"^dt\s*$")
    INT = re.compile(r"^\d+\s*$")
    TUP2 = re.compile(r"^\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*$")
    FD_SIMPLE = re.compile(r"^Fd\((\d+)\)\s*$")
    FD_WRAPPED = re.compile(r"^Fd\((\d+)\)$")

    # Complex structure patterns
    PRESTAT_DIR = re.compile(
        r"^Dir\(PrestatDir\s*\{\s*pr_name_len:\s*(\d+)\s*\}\)\s*$"
    )
    FDSTAT = re.compile(
        r"^Fdstat\s*\{\s*"
        r"fs_filetype:\s*([^,]+)\s*,\s*"
        r"fs_flags:\s*Fdflags\((0x[0-9a-fA-F]+)\)\s*,\s*"
        r"fs_rights_base:\s*Rights\(([^)]*)\)\s*,\s*"
        r"fs_rights_inheriting:\s*Rights\(([^)]*)\)\s*"
        r"\}\s*$"
    )
    FILESTAT = re.compile(
        r"^Filestat\s*\{\s*"
        r"dev:\s*(\d+)\s*,\s*"
        r"ino:\s*(\d+)\s*,\s*"
        r"filetype:\s*([^,]+)\s*,\s*"
        r"nlink:\s*(\d+)\s*,\s*"
        r"size:\s*(\d+)\s*,\s*"
        r"atim:\s*(\d+)\s*,\s*"
        r"mtim:\s*(\d+)\s*,\s*"
        r"ctim:\s*(\d+)\s*"
        r"\}\s*$"
    )

    # Exit patterns
    EXIT_I32 = re.compile(r"^Exited with i32 exit status\s+(-?\d+)\s*$", re.IGNORECASE)
    EXIT_INVALID = re.compile(
        r"^exit with invalid exit status outside of \[0\.\.126\)\s*$",
        re.IGNORECASE
    )

    # Parsing utility patterns
    KV = re.compile(r"([A-Za-z_]\w*)=")
    HEX = re.compile(r"0x[0-9a-fA-F]+")
    FLAGS = re.compile(r"^(Lookupflags|Oflags|Fdflags|Rights)\((.*)\)$", re.DOTALL)
    GUEST_PTR = re.compile(r"^\*guest\s+(0x[0-9a-fA-F]+)(?:/(\d+))?$")
    PTR_IN_TEXT = re.compile(r"\*guest\s+(0x[0-9a-fA-F]+)")


class ResultParser:
    """Handles parsing of execution result strings."""

    @staticmethod
    def split_rights(rights_blob: str) -> List[str]:
        """Parse pipe-separated rights: 'A | B | C' -> ['A', 'B', 'C']."""
        if not rights_blob:
            return []
        items = [r.strip() for r in rights_blob.split("|")]
        return [r for r in items if r]

    @staticmethod
    def parse(result_str: Optional[str]) -> Dict[str, Any]:
        """
        Parse result string into structured dict.

        Returns dict with schema:
            status: "ok" | "err" | "exit" | "unknown"
            errno: 0 on ok, 1 on err/unknown
            kind: payload kind (unit, int, tuple2, fd, fdstat, etc.)
            Plus kind-specific fields
        """
        if result_str is None:
            return {"status": "unknown", "errno": 1, "kind": "missing"}

        s = RegexPatterns.PREFIX.sub("", result_str.strip())

        # Check exit patterns
        m = RegexPatterns.EXIT_I32.match(s)
        if m:
            return {
                "status": "exit",
                "errno": 1,
                "kind": "exit_status_i32",
                "exit_status": int(m.group(1))
            }

        if RegexPatterns.EXIT_INVALID.match(s):
            return {"status": "exit", "errno": 1, "kind": "exit_status_invalid"}

        # Check error pattern
        m = RegexPatterns.ERR.match(s)
        if m:
            return {
                "status": "err",
                "errno": 1,
                "kind": "error",
                "error_inner": m.group(1)
            }

        # Check Ok pattern
        m = RegexPatterns.OK.match(s)
        if not m:
            return {"status": "unknown", "errno": 1, "kind": "text"}

        payload = m.group(1).strip()

        # Try payload patterns in order
        return (
            ResultParser._try_unit(payload)
            or ResultParser._try_dt(payload)
            or ResultParser._try_tuple2(payload)
            or ResultParser._try_fd(payload)
            or ResultParser._try_prestat_dir(payload)
            or ResultParser._try_fdstat(payload)
            or ResultParser._try_filestat(payload)
            or ResultParser._try_int(payload)
            or {"status": "ok", "errno": 0, "kind": "text"}
        )

    @staticmethod
    def _try_unit(payload: str) -> Optional[Dict[str, Any]]:
        if RegexPatterns.UNIT.match(payload):
            return {"status": "ok", "errno": 0, "kind": "unit"}
        return None

    @staticmethod
    def _try_dt(payload: str) -> Optional[Dict[str, Any]]:
        if RegexPatterns.DT.match(payload):
            return {"status": "ok", "errno": 0, "kind": "dt"}
        return None

    @staticmethod
    def _try_tuple2(payload: str) -> Optional[Dict[str, Any]]:
        m = RegexPatterns.TUP2.match(payload)
        if m:
            return {
                "status": "ok",
                "errno": 0,
                "kind": "tuple2",
            }
        return None

    @staticmethod
    def _try_fd(payload: str) -> Optional[Dict[str, Any]]:
        fd_dict = {0: "STDIN", 1: "STDOUT", 2: "STDERR"}
        m = RegexPatterns.FD_SIMPLE.match(payload)
        if m:
            return {"status": "ok", "errno": 0, "kind": "fd", "fd": fd_dict.get(int(m.group(1)), "OTHER")}
        return None

    @staticmethod
    def _try_prestat_dir(payload: str) -> Optional[Dict[str, Any]]:
        m = RegexPatterns.PRESTAT_DIR.match(payload)
        if m:
            return {
                "status": "ok",
                "errno": 0,
                "kind": "prestat_dir",
                "pr_name_len": int(m.group(1))
            }
        return None

    @staticmethod
    def _try_fdstat(payload: str) -> Optional[Dict[str, Any]]:
        m = RegexPatterns.FDSTAT.match(payload)
        if m:
            rb = ResultParser.split_rights(m.group(3))
            ri = ResultParser.split_rights(m.group(4))
            return {
                "status": "ok",
                "errno": 0,
                "kind": "fdstat",
                "fs_filetype": m.group(1).strip(),
                "fs_flags_hex": m.group(2),
                "rights_base": rights_id(rb),
                "rights_inheriting": rights_id(ri),
                "rights_base_n": len(rb),
                "rights_inheriting_n": len(ri),
            }
        return None

    @staticmethod
    def _try_filestat(payload: str) -> Optional[Dict[str, Any]]:
        m = RegexPatterns.FILESTAT.match(payload)
        if m:
            return {
                "status": "ok",
                "errno": 0,
                "kind": "filestat",
                "dev": int(m.group(1)),
                "ino": int(m.group(2)),
                "filetype": m.group(3).strip(),
                "nlink": int(m.group(4)),
                "size": int(m.group(5)),
            }
        return None

    @staticmethod
    def _try_int(payload: str) -> Optional[Dict[str, Any]]:
        if RegexPatterns.INT.match(payload):
            return {"status": "ok", "errno": 0, "kind": "int", "value": int(payload)}
        return None


class ArgumentParser:
    """Handles parsing and normalization of function arguments."""

    @staticmethod
    def split_kv_chunks(s: str) -> List[Tuple[str, str]]:
        """Split 'a=1 b=2 c=...' into [(a,'1'), (b,'2'), (c,'...')]."""
        s = (s or "").strip()
        if not s:
            return []

        hits = list(RegexPatterns.KV.finditer(s))
        if not hits:
            return []

        out = []
        for i, m in enumerate(hits):
            k = m.group(1)
            v_start = m.end()
            v_end = hits[i + 1].start() if i + 1 < len(hits) else len(s)
            v = s[v_start:v_end].strip()
            out.append((k, v))
        return out

    @staticmethod
    def ptr_token(addr: str, ptr_map: Dict[str, str]) -> str:
        """Map hex address to PTR0, PTR1, ... deterministically."""
        if addr not in ptr_map:
            ptr_map[addr] = f"PTR{len(ptr_map)}"
        return ptr_map[addr]

    @staticmethod
    def maybe_number(x: str):
        """Convert string to int/float if possible."""
        x = x.strip()
        if re.fullmatch(r"-?\d+", x):
            try:
                return int(x)
            except Exception:
                return x
        if re.fullmatch(r"-?\d+\.\d+", x):
            try:
                return float(x)
            except Exception:
                return x
        return x

    @staticmethod
    def parse_flag_blob(kind: str, inner: str) -> Dict[str, Any]:
        """Parse flag wrappers like Fdflags(0x0) or Rights(A | B)."""
        inner = inner.strip()

        if re.fullmatch(r"0x[0-9a-fA-F]+", inner):
            return {"kind": kind, "hex": inner, "rights": 0, "n": 0}

        items = [p.strip() for p in inner.split("|")]
        items = [p for p in items if p]
        return {"kind": kind, "hex": None, "rights": rights_id(items), "n": len(items)}

    @staticmethod
    def parse(args: Optional[str], ptr_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        if ptr_map is None:
            ptr_map = {}
        if not args:
            return {}

        parsed: Dict[str, Any] = {}
        for k, v in ArgumentParser.split_kv_chunks(args):
            v = v.strip()
            m = RegexPatterns.GUEST_PTR.match(v)
            if m:
                addr, slash_len = m.group(1), m.group(2)
                tok = ArgumentParser.ptr_token(addr, ptr_map)
                parsed[k] = tok
                if slash_len is not None:
                    parsed[f"{k}_len"] = int(slash_len)
                continue
            m = RegexPatterns.FD_WRAPPED.match(v)
            if m:
                fd = int(m.group(1))
                parsed[k] = fd
                continue
            m = RegexPatterns.FLAGS.match(v)
            if m:
                kind, inner = m.group(1), m.group(2)
                blob = ArgumentParser.parse_flag_blob(kind, inner)
                parsed[k] = blob
                continue
            if RegexPatterns.PTR_IN_TEXT.search(v):
                def repl(mm):
                    return f"*guest {ArgumentParser.ptr_token(mm.group(1), ptr_map)}"
                v_norm = RegexPatterns.PTR_IN_TEXT.sub(repl, v)
                parsed[k] = v_norm
                continue
            vv = ArgumentParser.maybe_number(v)
            parsed[k] = vv
        return parsed
