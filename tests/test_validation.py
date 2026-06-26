from fastapi import HTTPException

from src.utils.validation import allowed_extension, ensure_file_size


def test_allowed_extension() -> None:
    assert allowed_extension("sample.csv", {"csv"})
    assert not allowed_extension("sample.exe", {"csv"})


def test_ensure_file_size() -> None:
    ensure_file_size(b"abc", 1)

