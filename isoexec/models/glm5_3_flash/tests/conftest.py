"""Record test OOMs so later tests in this process refuse graph capture."""


def pytest_runtest_makereport(item, call):
    if call.excinfo is not None:
        from isoexec.models.glm5_3_flash import graphs

        graphs.observe(call.excinfo.value, f"pytest {item.nodeid} ({call.when})")
