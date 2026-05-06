import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Pass test result to Allure for step-level status tracking."""
    outcome = yield
    report = outcome.get_result()
    # Store user_properties on the report for potential downstream use
    report.user_properties = item.user_properties

