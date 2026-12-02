# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import io
import sys

import pytest

from atif_cli.errors import ClassifiedError
from atif_cli.output import OutputFormat, emit_error, emit_json, emit_row_batches


def test_tsv_quotes_tabs_and_newlines(capsys: pytest.CaptureFixture[str]) -> None:
    text = '调用\t"tool"\n' * 100
    emit_row_batches(["id", "text"], [[(1, text)], [(2, "✓")]], OutputFormat.TSV)
    rows = csv.reader(io.StringIO(capsys.readouterr().out), delimiter="\t")
    assert list(rows) == [["id", "text"], ["1", text], ["2", "✓"]]


def test_json_keeps_unicode_in_rows_payloads_and_errors(capsys: pytest.CaptureFixture[str]) -> None:
    text = "工具✓"
    emit_row_batches(["消息"], [[(text,)]], OutputFormat.JSON)
    assert capsys.readouterr().out == '[{"消息": "工具✓"}]\n'
    emit_json({"text": text})
    assert text in capsys.readouterr().out
    emit_error(ClassifiedError(kind="invalid_input", exit_code=64, message=text), OutputFormat.JSON)
    assert text in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "win32", reason="Windows redirected stream defaults")
def test_windows_cli_writes_utf8_to_ansi_pipes(monkeypatch: pytest.MonkeyPatch) -> None:
    from loguru import logger

    from atif_cli import app as app_module

    out, err = io.BytesIO(), io.BytesIO()
    text = "工具🌙"

    def emit(*_args: object, **_kwargs: object) -> None:
        emit_json({"text": text})
        emit_error(
            ClassifiedError(kind="invalid_input", exit_code=64, message=text), OutputFormat.JSON
        )

    with (
        io.TextIOWrapper(out, encoding="gbk") as stdout,
        io.TextIOWrapper(err, encoding="gbk") as stderr,
    ):
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stdout", stdout)
            mp.setattr(sys, "stderr", stderr)
            mp.setattr(app_module, "app", emit)
            try:
                app_module.main()
            finally:
                logger.remove()
        stdout.flush()
        stderr.flush()
        assert text.encode("utf-8") in out.getvalue()
        assert text.encode("utf-8") in err.getvalue()
