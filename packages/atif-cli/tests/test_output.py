# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import io
from typing import TYPE_CHECKING

from atif_cli.errors import ClassifiedError
from atif_cli.output import OutputFormat, emit_error, emit_json, emit_row_batches

if TYPE_CHECKING:
    import pytest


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
