import json
from zipfile import ZipFile

from src.evaluation.eda import inspect_dataset


def test_inspects_original_flow_archive_without_modifying_input(tmp_path):
    archive_path = tmp_path / "flows.zip"
    morning = "3/7/2017 8:55:58,BENIGN,10,Infinity,6\n"
    csv = (
        " Timestamp, Label, Flow Duration, Flow Bytes/s, Protocol\n"
        + morning + morning
        + "3/7/2017 1:00,Web Attack \u2013 Example,-1,4,6\n"
        + ",,,,\n"
    )
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("TrafficLabelling /Monday.csv", csv.encode("cp1252"))
    original = archive_path.read_bytes()

    output = tmp_path / "eda"
    report = inspect_dataset(archive_path, output)

    assert report["csv_rows"] == 4
    assert report["records"] == 3
    assert report["empty_rows"] == 1
    assert report["duplicate_records_within_files"] == 1
    assert report["infinite_values"] == 2
    assert report["unparsed_timestamps"] == 0
    assert report["labels"] == {"BENIGN": 2, "Web Attack \u2013 Example": 1}
    assert report["files"][0]["timestamp_min"] == "2017-07-03T08:55:58"
    assert report["files"][0]["timestamp_max"] == "2017-07-03T13:00:00"
    assert json.loads((output / "dataset_summary.json").read_text(encoding="utf-8")) == report
    assert len(list(output.glob("*.png"))) == 3
    assert archive_path.read_bytes() == original
