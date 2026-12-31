import zipfile
from pathlib import Path

import pytest

from fetch_ueyes import ZIP_NAME, find_dataset_dir, md5_file, summary, unpack, verify


def test_md5_file_and_verify_rejects_mismatch(tmp_path: Path) -> None:
    archive = tmp_path / ZIP_NAME
    archive.write_bytes(b"hello")
    import hashlib

    expected = hashlib.md5(b"hello").hexdigest()
    assert md5_file(archive) == expected
    assert verify(tmp_path, expected) == archive
    with pytest.raises(SystemExit):
        verify(tmp_path, "0" * 32)


def test_unpack_and_find_nested_dataset(tmp_path: Path) -> None:
    archive = tmp_path / ZIP_NAME
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("UEyes_dataset/info.csv", "Image Name,Category,Block,Train/Test\n")
    import hashlib

    expected = hashlib.md5(archive.read_bytes()).hexdigest()
    result = verify(tmp_path, expected)
    assert result == archive
    dataset_dir = unpack(tmp_path, expected)
    assert dataset_dir == tmp_path / "UEyes_dataset"
    assert find_dataset_dir(tmp_path) == dataset_dir


def test_summary_counts_rows_and_splits(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "UEyes_dataset"
    (dataset_dir / "images").mkdir(parents=True)
    (dataset_dir / "images" / "a.png").write_bytes(b"x")
    (dataset_dir / "images" / "b.png").write_bytes(b"x")
    (dataset_dir / "info.csv").write_text(
        "Image Name,Category,Block,Train/Test\n"
        "a.png,webpage,1,training\n"
        "b.png,poster,2,test\n",
        encoding="utf-8",
    )
    result = summary(tmp_path)
    info = result["metadata_csv"]
    assert info["rows"] == 2  # type: ignore[index]
    assert info["split_column"] == "Train/Test"  # type: ignore[index]
    assert info["counts"]["by_split"]["training"] == 1  # type: ignore[index]
    assert info["counts"]["by_split"]["test"] == 1  # type: ignore[index]
