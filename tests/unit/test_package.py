import taskflow


def test_package_exposes_version() -> None:
    assert taskflow.__version__ == "0.1.0"
