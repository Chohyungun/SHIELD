"""실제 Gradle XML 결과가 없거나 demo 시험이 누락·skip되면 인계를 통과시키지 않는다."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from mobile.tools.demo_build_check import check_unit_test_results

DEMO_CLASS = "org.nova508.ondevice.demo.DemoBundleTest"
DEMO_METHODS = (
    "fixedSessionUsesActualModelAndSyntheticFiles",
    "summaryUsesCurrentSessionAndPreservesZeroDetectionsAndHolds",
    "installsVerifiedPairAndRejectsTamperedAsset",
    "actualLiteRtOutputsPassProductionPostprocessAndEventBuilder",
)


def results(build, debug_count=287, demo_methods=DEMO_METHODS, include_delivery=True, common_count=276):
    suites = [
        ("debug", "org.nova508.ondevice.BaselineTest", [f"test{i}" for i in range(debug_count - 11)]),
        ("debug", "org.nova508.ondevice.s1.ProbeLifecycleTest", [f"test{i}" for i in range(11)]),
        ("demo", "org.nova508.ondevice.BaselineTest", [f"test{i}" for i in range(common_count)]),
        ("demo", DEMO_CLASS, demo_methods),
    ]
    if include_delivery:
        for name in ("DeliverySenderTest", "LoopbackHttpTest", "DeliveryViewTest", "DemoFlightTest",
                     "DemoScreenTest"):
            source = Path(f"mobile/app/src/testDemo/java/org/nova508/ondevice/demo/{name}.kt").read_text()
            suites.append(("demo", "org.nova508.ondevice.demo." + name,
                           re.findall(r"@Test\s+fun\s+(\w+)\(", source)))
    for variant, name, methods in suites:
        root = ET.Element("testsuite", {"name": name, "tests": str(len(methods)),
                                       "failures": "0", "errors": "0", "skipped": "0"})
        for method in methods:
            ET.SubElement(root, "testcase", {"classname": name, "name": method})
        target = build / f"test-results/test{variant.title()}UnitTest/TEST-{name}.xml"
        target.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(root).write(target)


def test_actual_demo_methods_and_debug_floor_are_required(tmp_path):
    results(tmp_path)
    counts = check_unit_test_results(tmp_path)
    # 합성 XML의 수이며 Gradle 실행 수가 아니다.
    assert counts == {"debug": 287, "demo": 325, "demo_specific": 49, "demo_common": 276}


@pytest.mark.parametrize("common_count", [0, 275])
def test_missing_common_demo_tests_are_rejected(tmp_path, common_count):
    results(tmp_path, common_count=common_count)
    with pytest.raises(ValueError, match="common"):
        check_unit_test_results(tmp_path)


def test_same_count_of_unrelated_cases_cannot_replace_common_tests(tmp_path):
    results(tmp_path)
    path = tmp_path / "test-results/testDemoUnitTest/TEST-org.nova508.ondevice.BaselineTest.xml"
    root = ET.parse(path).getroot()
    root.find("testcase").set("name", "unrelated_test")
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError, match="common"):
        check_unit_test_results(tmp_path)


def test_stage_a_results_alone_cannot_pass_stage_b(tmp_path):
    results(tmp_path, include_delivery=False)
    with pytest.raises(ValueError, match="demo"):
        check_unit_test_results(tmp_path)


@pytest.mark.parametrize("fault", ["missing_method", "skipped", "debug_leak"])
def test_delivery_results_must_really_execute_in_demo_only(tmp_path, fault):
    results(tmp_path)
    directory = tmp_path / "test-results/testDemoUnitTest"
    path = directory / "TEST-org.nova508.ondevice.demo.DeliverySenderTest.xml"
    root = ET.parse(path).getroot()
    if fault == "missing_method":
        root.remove(root.find("testcase"))
        root.set("tests", str(len(root.findall("testcase"))))
    elif fault == "skipped":
        ET.SubElement(root.find("testcase"), "skipped")
    else:
        path = tmp_path / "test-results/testDebugUnitTest" / path.name
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError):
        check_unit_test_results(tmp_path)


@pytest.mark.parametrize("suite", ["DemoFlightTest", "DeliverySenderTest", "DeliveryViewTest"])
def test_stage_e_methods_are_required_by_name(tmp_path, suite):
    """단계 E: 직접 촬영 운용 시험과 출처 허용 시험이 빠지거나 옛 이름으로 바뀌면 통과시키지 않는다."""
    results(tmp_path)
    path = tmp_path / f"test-results/testDemoUnitTest/TEST-org.nova508.ondevice.demo.{suite}.xml"
    root = ET.parse(path).getroot()
    names = {case.get("name") for case in root.findall("testcase")}
    required = {"DemoFlightTest": "standInSyntheticAndEventlessModelsAreRefused",
                "DeliverySenderTest": "v0MissingWrongIdAndDisallowedOriginBodiesAreNotSent",
                "DeliveryViewTest": "chooserIncludesOnlyTheRequestedV02SessionOfAllowedOrigins"}[suite]
    assert required in names
    for case in root.findall("testcase"):
        if case.get("name") == required:
            case.set("name", "renamedAway")
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError, match="demo"):
        check_unit_test_results(tmp_path)


def test_flight_results_alone_missing_is_rejected(tmp_path):
    results(tmp_path)
    (tmp_path / "test-results/testDemoUnitTest/TEST-org.nova508.ondevice.demo.DemoFlightTest.xml").unlink()
    with pytest.raises(ValueError, match="demo"):
        check_unit_test_results(tmp_path)


@pytest.mark.parametrize("required", ["noticesKeepTheScopeStatement", "boxFollowsTheFrameAndStaysInsideIt",
                                      "otherTextIsKeptAsANoteNotGuessed"])
def test_stage_f_screen_methods_are_required_by_name(tmp_path, required):
    """단계 F: 주장 범위 문구 · 상자 좌표 · 상태 줄 해석 시험이 빠지거나 이름이 바뀌면 통과시키지 않는다."""
    results(tmp_path)
    path = tmp_path / "test-results/testDemoUnitTest/TEST-org.nova508.ondevice.demo.DemoScreenTest.xml"
    root = ET.parse(path).getroot()
    assert required in {case.get("name") for case in root.findall("testcase")}
    for case in root.findall("testcase"):
        if case.get("name") == required:
            case.set("name", "renamedAway")
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError, match="demo"):
        check_unit_test_results(tmp_path)


def test_screen_results_alone_missing_is_rejected(tmp_path):
    results(tmp_path)
    (tmp_path / "test-results/testDemoUnitTest/TEST-org.nova508.ondevice.demo.DemoScreenTest.xml").unlink()
    with pytest.raises(ValueError, match="demo"):
        check_unit_test_results(tmp_path)


@pytest.mark.parametrize("fault", ["missing", "only_three", "skip", "failure", "error", "debug_shrunk"])
def test_missing_skipped_or_failed_results_are_not_a_pass(tmp_path, fault):
    if fault != "missing":
        results(tmp_path, debug_count=286 if fault == "debug_shrunk" else 287,
                demo_methods=DEMO_METHODS[:-1] if fault == "only_three" else DEMO_METHODS)
    if fault in {"skip", "failure", "error"}:
        path = next((tmp_path / "test-results/testDemoUnitTest").glob("*.xml"))
        root = ET.parse(path).getroot()
        ET.SubElement(root.find("testcase"), "skipped" if fault == "skip" else fault)
        ET.ElementTree(root).write(path)
    with pytest.raises(ValueError):
        check_unit_test_results(tmp_path)


def test_repeated_method_cannot_impersonate_four_distinct_tests(tmp_path):
    results(tmp_path, demo_methods=(DEMO_METHODS[0],) * 4)
    with pytest.raises(ValueError):
        check_unit_test_results(tmp_path)
