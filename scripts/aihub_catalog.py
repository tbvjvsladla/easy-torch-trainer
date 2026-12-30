#!/usr/bin/env python3
"""Search AI Hub and print readable dataset descriptions through its official MCP server.

One dataset reply is about 270,000 characters of nested JSON and HTML. This script starts
the server, asks it, and prints only the text a reader needs, so every harness gets the
same result without registering the server. Nothing here downloads dataset files.

Run from the repository root:
    python3 -m scripts.aihub_catalog search 법률 판결 [--realm 법률] [--type 텍스트]
    python3 -m scripts.aihub_catalog show 580 [71841 ...] [--brief]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import html
import html.parser
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

from trainer import envfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# The server also writes its log below this folder.
SERVER_DIR = REPO_ROOT / "temp" / "aihub_mcp"

SERVER_URL = (
    "https://github.com/aihub-git/AIHub-MCP/releases/download/AIHub-MCP/mcp-server-0.0.1-SNAPSHOT.jar"
)
# Hash of the reviewed release (2026-07-10). Read a new release before updating it.
SERVER_SHA256 = "e496c8fffa0233abc3a9a3950ae8b4b309b8693aef6a99af4f2a6a36d2e97e05"
MIN_JAVA_MAJOR = 17
REPLY_TIMEOUT_SECONDS = 60
MAX_ROWS = 200

REALM_CODES = {
    "영상이미지": "REALM001",
    "한국어": "REALM002",
    "교통물류": "REALM003",
    "농축수산": "REALM004",
    "재난안전환경": "REALM005",
    "헬스케어": "REALM006",
    "문화관광": "REALM008",
    "스포츠": "REALM009",
    "교육": "REALM010",
    "로봇": "REALM011",
    "제조": "REALM012",
    "지식재산": "REALM013",
    "법률": "REALM014",
    "금융": "REALM015",
}
TYPE_CODES = {
    "이미지": "DATA001",
    "비디오": "DATA002",
    "텍스트": "DATA003",
    "오디오": "DATA004",
    "3D": "DATA005",
    "센서": "DATA006",
}

MISSING = "(공개 정보 없음)"
_ESCAPED_TAG = re.compile(r"&lt;/?(?:p|div|table|tr|td|span|strong|br|img)\b")
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_BLOCK_TAGS = frozenset({"p", "div", "li", "caption", "table", "tr", "h1", "h2", "h3", "h4", "h5", "h6"})


class Error(Exception):
    """Raised when the server cannot run or does not answer a request."""


@dataclasses.dataclass(frozen=True)
class DatasetFile:
    """One downloadable file of a dataset."""

    filekey: str
    name: str
    path: str
    size: int


@dataclasses.dataclass(frozen=True)
class Dataset:
    """Public description of one dataset, without the staff contacts AI Hub sends along.

    Attributes:
        class_code: AI Hub's classification code; DATACLDETAIL001 means open data.
        sections: Titles and readable text, in reading order.
        files: Files that can be downloaded, with their exact sizes.
    """

    number: str
    name: str
    url: str
    class_code: str
    sections: Mapping[str, str]
    files: Sequence[DatasetFile]


def parse_java_major(banner: str) -> int:
    """Return the major version in the output of `java -version`, or 0 if there is none."""
    match = re.search(r'version "(\d+)', banner)
    return int(match.group(1)) if match else 0


def ensure_server_file() -> pathlib.Path:
    """Return the path of the reviewed server file, downloading it if absent.

    Raises:
        Error: If the file differs from the reviewed release.
    """
    path = SERVER_DIR / SERVER_URL.rsplit("/", 1)[1]
    if not path.is_file():
        SERVER_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with urllib.request.urlopen(SERVER_URL, timeout=60) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        partial.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SERVER_SHA256:
        raise Error(
            f"AI Hub MCP server does not match the reviewed release: SHA-256 {digest}. "
            f"Review {path} before updating SERVER_SHA256, or delete it to download it again."
        )
    return path


def server_command() -> list[str]:
    """Return the command that starts the server.

    Raises:
        Error: If Java is missing or too old.
    """
    java = shutil.which("java")
    banner = (
        subprocess.run([java, "-version"], capture_output=True, text=True, check=False).stderr if java else ""
    )
    if parse_java_major(banner) < MIN_JAVA_MAJOR:
        raise Error(
            f"Java {MIN_JAVA_MAJOR} or later is needed, for example: sudo apt install openjdk-21-jre-headless"
        )
    return [str(java), "-jar", str(ensure_server_file())]


class Server:
    """A running AI Hub MCP server; use it as a context manager."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self._last_id = 0

    def __enter__(self) -> Server:
        api_key = envfile.read_env_value("AIHUB_APIKEY")
        if not api_key:
            raise Error("AIHUB_APIKEY is missing; add it to envs/.env")
        command = server_command()
        SERVER_DIR.mkdir(parents=True, exist_ok=True)
        # The server reads a different variable name. It gets no other secret from this process.
        environment = {name: os.environ[name] for name in ("PATH", "HOME", "JAVA_HOME") if name in os.environ}
        environment |= {"AIHUB_API_KEY": api_key, "LC_ALL": "C.UTF-8"}
        self._process = subprocess.Popen(
            command,
            cwd=SERVER_DIR,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
        try:
            client = {"name": "aihub-catalog", "version": "1"}
            self._request(
                "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": client}
            )
            self._send({"method": "notifications/initialized"})
        except Error:
            self._stop()
            raise
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self._stop()

    def call(self, tool: str, **arguments: object) -> Any:
        """Call one MCP tool and return its decoded JSON answer.

        Raises:
            Error: If the server reports a failure or stops answering.
        """
        result = self._request("tools/call", {"name": tool, "arguments": arguments})
        text = "".join(part.get("text", "") for part in result.get("content", []))
        if result.get("isError"):
            raise Error(f"AI Hub rejected {tool} {arguments}: {text}")
        return json.loads(text)

    def _send(self, message: Mapping[str, object]) -> None:
        try:
            self._process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            self._process.stdin.flush()
        except BrokenPipeError:
            pass  # The missing reply is reported by _request.

    def _request(self, method: str, params: Mapping[str, object]) -> Mapping[str, Any]:
        self._last_id += 1
        timed_out = threading.Event()

        def give_up() -> None:
            timed_out.set()
            self._process.kill()

        timer = threading.Timer(REPLY_TIMEOUT_SECONDS, give_up)
        timer.start()
        try:
            self._send({"id": self._last_id, "method": method, "params": params})
            for line in self._process.stdout:
                message = json.loads(line)
                if message.get("id") == self._last_id:
                    if "error" in message:
                        raise Error(f"AI Hub MCP server refused {method}: {message['error']}")
                    return message["result"]
        finally:
            timer.cancel()
        if timed_out.is_set():
            raise Error(f"AI Hub MCP server gave no reply to {method} within {REPLY_TIMEOUT_SECONDS} seconds")
        raise Error(f"AI Hub MCP server stopped during {method}; see {SERVER_DIR / 'logs'}")

    def _stop(self) -> None:
        self._process.stdin.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process.stdout.close()


class _TextExtractor(html.parser.HTMLParser):
    """Collects text, writing each table row as one "a | b" line."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._text: list[str] = []
        self._row: list[str] | None = None
        self._in_cell = False

    def _take_text(self) -> str:
        text = " ".join("".join(self._text).split())
        self._text = []
        return text

    def _end_line(self) -> None:
        text = self._take_text()
        if text:
            self.lines.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            alt = dict(attrs).get("alt")
            self._text.append(f" [이미지: {alt}] " if alt else " [이미지] ")
        elif tag in ("td", "th"):
            self._in_cell = True
        elif self._in_cell:
            self._text.append(" ")
        elif tag == "br" or tag in _BLOCK_TAGS:
            self._end_line()
        if tag == "tr":
            self._row = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            text = self._take_text()
            if self._row is not None:
                self._row.append(text)
            self._in_cell = False
        elif tag == "tr" and self._row is not None:
            line = " | ".join(self._row).rstrip(" |")
            if line:
                self.lines.append(line)
            self._row = None
        elif tag in _BLOCK_TAGS and not self._in_cell:
            self._end_line()

    def handle_data(self, data: str) -> None:
        self._text.append(data)

    def close(self) -> None:
        super().close()
        self._end_line()


def html_to_text(source: str) -> str:
    """Convert a description field to plain text; AI Hub escapes some of its HTML twice."""
    if _ESCAPED_TAG.search(source):
        source = html.unescape(source)
    if not _TAG.search(source):
        return "\n".join(line.strip() for line in html.unescape(source).splitlines() if line.strip())
    extractor = _TextExtractor()
    extractor.feed(source)
    extractor.close()
    return "\n".join(extractor.lines)


def _value(fields: Mapping[str, Any] | None, key: str) -> Any:
    return ((fields or {}).get(key) or {}).get("value")


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return html_to_text(str(value))


def _records_to_text(records: Sequence[Mapping[str, Any]] | None) -> str:
    lines = []
    for record in records or []:
        cells = [_to_text(field.get("value")) for field in record.values()]
        lines.append(" / ".join(cell for cell in cells if cell))
    return "\n".join(line for line in lines if line)


def _labelled_text(fields: Mapping[str, Any] | None) -> str:
    pairs = ((field.get("label"), _to_text(field.get("value"))) for field in (fields or {}).values())
    return "\n".join(f"{label}: {text}" for label, text in pairs if text)


def fetch_dataset(server: Server, number: str) -> Dataset:
    """Read the public description and file list of one dataset.

    Raises:
        Error: If AI Hub has no such dataset or the server fails.
    """
    detail = server.call("getDataSet", id=int(number))
    if not detail or not detail.get("주요 정보"):
        raise Error(f"AI Hub has no dataset {number}")
    core, overview = detail["주요 정보"], detail.get("데이터 개요")
    keywords = [entry.get("codeEtc", "") for entry in _value(core, "aiLrnDataMainKwrds") or []]
    basics = {
        "분야": _to_text(_value(core, "dataRealmNm")),
        "유형": _to_text(_value(core, "dataTys")),
        "구축년도": _to_text(_value(core, "dataCnstcYear")),
        "키워드": ", ".join(filter(None, keywords)),
    }
    return Dataset(
        number=number,
        name=_to_text(_value(core, "dataNm")),
        url=_to_text(_value(core, "url")),
        class_code=_to_text(_value(core, "dataClDetailCode")),
        sections={
            "기본 정보": "\n".join(f"{label}: {text}" for label, text in basics.items() if text),
            "소개": _to_text(_value(overview, "dataIntrcn")),
            "구축 목적": _to_text(_value(overview, "cnstcPurps")),
            "구조표": _labelled_text(detail.get("메타데이터 구조표")),
            "통계": _to_text(_value(core, "dataStatsDc")),
            "데이터 구조": _to_text(_value(detail.get("어노테이션 포맷 및 데이터 구조"), "detailDataDc")),
            "활용 모델": _to_text(_value(core, "prcuseAiModelDc")),
            "성능지표": _records_to_text(_value(detail.get("데이터 성능지표"), "prfomncScoreList")),
            "변경 이력": _records_to_text(_value(overview, "entityDataChghstList")),
        },
        files=[
            DatasetFile(
                filekey=str(_value(entry, "fileSn")),
                name=str(_value(entry, "streFileNm")),
                path=str(_value(entry, "fileStreCours")),
                size=int(_value(entry, "fileSize") or 0),
            )
            for entry in _value(detail.get("파일 목록(API 다운로드)"), "fileList") or []
        ],
    )


def load_dataset(number: str) -> Dataset:
    """Start the server, read one dataset, and stop the server."""
    with Server() as server:
        return fetch_dataset(server, number)


def format_size(size: int) -> str:
    """Return a byte count in the largest binary unit that keeps it at 1 or more."""
    amount = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TiB"


def format_dataset(dataset: Dataset, brief: bool) -> str:
    """Return the description as text; the brief form is enough to group candidates."""
    lines = [f"# {dataset.number} {dataset.name}", dataset.url]
    for title, text in dataset.sections.items():
        if brief and title not in ("기본 정보", "소개", "구축 목적", "구조표"):
            continue
        lines += ["", f"## {title}", text or MISSING]
    total = format_size(sum(file.size for file in dataset.files))
    lines += ["", f"## 파일 ({len(dataset.files)}개, {total})"]
    if not brief:
        lines += [f"{file.filekey} | {format_size(file.size)} | {file.path}" for file in dataset.files]
    return "\n".join(lines)


def _access_status(row: Mapping[str, Any]) -> str:
    if _value(row, "dwldStpgeAt") == "Y":
        return "다운로드 중지"
    if _value(row, "safetySpceAt") == "Y" or _value(row, "safetyZoneDataSetKey"):
        return "안심존"
    return "자동승인" if _value(row, "atmcConfmAt") == "Y" else "승인 심사"


def _search(keywords: Sequence[str], realm: str | None, data_type: str | None) -> None:
    queries: dict[str, dict[str, str]] = {keyword: {"keyword": keyword} for keyword in keywords}
    if realm:
        queries[f"분야:{realm}"] = {"realmCode": REALM_CODES[realm]}
    type_filter = {"dataType": TYPE_CODES[data_type]} if data_type else {}

    rows: dict[str, Mapping[str, Any]] = {}
    matches: dict[str, list[str]] = {}
    with Server() as server:
        for label, query in queries.items():
            found = server.call("searchDataSets", **query, **type_filter, limit=MAX_ROWS)
            total, items = found["totalCount"], found["items"]
            print(f"{label}: {total}건" + (f" 중 {len(items)}건만 표시" if total > len(items) else ""))
            for row in items:
                number = str(_value(row, "dataSetSn"))
                rows[number] = row
                matches.setdefault(number, []).append(label)

    print(f"\n합계 {len(rows)}건 (중복 제외)\n")
    print("| 번호 | 이름 | 분야 | 연도 | 유형 | 용량 | 받은 수 | 이용 신청 | 일치 | 주소 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for number in sorted(rows, key=lambda number: (len(matches[number]), int(number)), reverse=True):
        row = rows[number]
        cells = [
            number,
            _to_text(_value(row, "dataNm")),
            _to_text(_value(row, "dataRealmNm")),
            _to_text(_value(row, "dataCnstcYear")),
            _to_text(_value(row, "dataTys")),
            format_size(int(_value(row, "s3FileSize") or 0)),
            _to_text(_value(row, "dwldCnt")),
            _access_status(row),
            ", ".join(matches[number]),
            _to_text(_value(row, "url")),
        ]
        print("| " + " | ".join(cells) + " |")


def _show(numbers: Sequence[str], brief: bool) -> None:
    with Server() as server:
        for number in numbers:
            print(format_dataset(fetch_dataset(server, number), brief), end="\n\n")


def _java_install_guide() -> str:
    if shutil.which("apt-get"):
        return "sudo apt update && sudo apt install -y openjdk-21-jre-headless"
    if shutil.which("dnf"):
        return "sudo dnf install -y java-21-openjdk-headless"
    if shutil.which("brew"):
        return "brew install openjdk@21"
    return "Install OpenJDK 17 or later (e.g. openjdk-21-jre-headless) via your OS package manager."


def _check_environment(install_python: bool) -> dict[str, Any]:
    """Check Java 17+, Python packages (pyyaml), MCP JAR cache, and AIHUB_APIKEY presence."""
    required_python = (("pyyaml", "yaml"),)
    missing_python: list[str] = []
    installed_python: list[str] = []

    for pkg_name, import_name in required_python:
        if importlib.util.find_spec(import_name) is None:
            missing_python.append(pkg_name)

    if missing_python and install_python:
        pip_cmd = [sys.executable, "-m", "pip", "install"]
        if sys.prefix == sys.base_prefix:
            pip_cmd.append("--user")
        pip_cmd.extend(missing_python)
        proc = subprocess.run(pip_cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            installed_python.extend(missing_python)
            missing_python = [
                pkg for pkg, mod in required_python if importlib.util.find_spec(mod) is None
            ]
        else:
            raise Error(f"Python package install failed ({' '.join(pip_cmd)}): {proc.stderr.strip()}")

    java_path = shutil.which("java")
    java_banner = (
        subprocess.run([java_path, "-version"], capture_output=True, text=True, check=False).stderr
        if java_path
        else ""
    )
    java_major = parse_java_major(java_banner)
    java_ok = java_major >= MIN_JAVA_MAJOR
    jar_path = SERVER_DIR / SERVER_URL.rsplit("/", 1)[1]
    api_key_set = bool(envfile.read_env_value("AIHUB_APIKEY"))

    return {
        "ready": java_ok and not missing_python,
        "java": {
            "ok": java_ok,
            "major": java_major,
            "min_major": MIN_JAVA_MAJOR,
            "install_guide": "" if java_ok else _java_install_guide(),
        },
        "python_packages": {
            "ok": not missing_python,
            "missing": missing_python,
            "installed_now": installed_python,
            "install_command": (
                f"{sys.executable} -m pip install {' '.join(missing_python)}" if missing_python else ""
            ),
        },
        "mcp_jar_cached": jar_path.is_file(),
        "aihub_apikey_configured": api_key_set,
    }


def _doctor(install_python: bool, as_json: bool) -> int:
    report = _check_environment(install_python=install_python)
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        java_info = report["java"]
        py_info = report["python_packages"]
        print(f"Java >= {MIN_JAVA_MAJOR}: {'OK (v' + str(java_info['major']) + ')' if java_info['ok'] else 'MISSING'}")
        if not java_info["ok"]:
            print(f"  Install guide: {java_info['install_guide']}")
        print(f"Python packages (pyyaml): {'OK' if py_info['ok'] else 'MISSING ' + ', '.join(py_info['missing'])}")
        if py_info["installed_now"]:
            print(f"  Installed now: {', '.join(py_info['installed_now'])}")
        if not py_info["ok"]:
            print(f"  Auto-install: python3 -m scripts.aihub_catalog doctor --install-python")
        print(f"AI Hub MCP JAR cached: {'yes' if report['mcp_jar_cached'] else 'no (auto-downloads on first run)'}")
        print(f"AIHUB_APIKEY in envs/.env: {'configured' if report['aihub_apikey_configured'] else 'not set (required only for fetch_aihub --approved)'}")
        print("Result:", "READY" if report["ready"] else "MISSING_DEPENDENCIES")
    return 0 if report["ready"] else 1


def dataset_number(value: str) -> str:
    """Return the value if it is a dataset number; for use as an argparse type."""
    if not value.isdecimal():
        raise argparse.ArgumentTypeError(f"not a dataset number: {value!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for scripts.aihub_catalog."""
    parser = argparse.ArgumentParser(prog="python3 -m scripts.aihub_catalog")
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", help="List datasets that match any of the keywords.")
    search.add_argument("keywords", nargs="+")
    search.add_argument("--realm", choices=REALM_CODES, help="Also list every dataset of this field.")
    search.add_argument("--type", choices=TYPE_CODES, help="Keep only this kind of data.")

    show = commands.add_parser("show", help="Describe datasets: purpose, structure, statistics, files.")
    show.add_argument("numbers", nargs="+", type=dataset_number)
    show.add_argument(
        "--brief", action="store_true", help="Leave out structure, statistics and the file list."
    )

    doctor = commands.add_parser(
        "doctor", help="Check Java 17+ and Python dependencies (optionally install missing Python packages)."
    )
    doctor.add_argument(
        "--install-python",
        action="store_true",
        help="Install missing Python packages (e.g. pyyaml) into the active Python environment.",
    )
    doctor.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "search":
            _search(args.keywords, args.realm, args.type)
        elif args.command == "doctor":
            return _doctor(install_python=bool(args.install_python), as_json=bool(args.json))
        else:
            _show(args.numbers, args.brief)
    except (Error, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
