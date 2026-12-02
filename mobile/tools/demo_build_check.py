"""Gradle이 생성한 병합 매니페스트와 JUnit XML을 확인한다."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

A = "{http://schemas.android.com/apk/res/android}"
DEMO_ACTIVITY = "org.nova508.ondevice.demo.DemoActivity"
# 내부 화면 후보 목록이다. 외부 공개 여부와 앱 소속 activity 목록을 따로 검사한다.
PRIVATE_DEMO_ACTIVITIES = {
    "com.google.android.play.core.common.PlayCoreDialogWrapperActivity",
    "org.nova508.ondevice.demo.report.ReportActivity",
}
DEMO_TEST_CLASS = "org.nova508.ondevice.demo.DemoBundleTest"
DEBUG_ONLY_TEST_CLASSES = {
    "org.nova508.ondevice.s1.ProbeLifecycleTest",
    "org.nova508.ondevice.s1.ProbeStorageTest",
    "org.nova508.ondevice.s1.S1SelfCheckTest",
}
DEMO_TEST_METHODS = {
    "fixedSessionUsesActualModelAndSyntheticFiles",
    "summaryUsesCurrentSessionAndPreservesZeroDetectionsAndHolds",
    "installsVerifiedPairAndRejectsTamperedAsset",
    "actualLiteRtOutputsPassProductionPostprocessAndEventBuilder",
}
DEMO_SUITES = {
    DEMO_TEST_CLASS: DEMO_TEST_METHODS,
    "org.nova508.ondevice.demo.DeliverySenderTest": {
        "createdAndDuplicateRequireReceiptsAndKeepServerHashSeparate",
        "statusMatrixIsManualOnlyAndDoesNotPersistResponseText",
        "timeoutAndIoFailureStayUncertainUntilManualRetry",
        "malformedReceiptsNeverAck",
        "v0MissingWrongIdAndDisallowedOriginBodiesAreNotSent",
        "ownCaptureBodyIsSentUnderTheSameRules",
        "changedBodyCannotBeSentOnRetry",
        "duplicateTapsAreRejectedWhileOneRequestIsInFlight",
        "sendingRecoveryRequiresANewManualSendAndKeepsAttemptCount",
        "storageFailuresDoNotSendOrPretendToHaveSavedAReceipt",
        "demoWireLimitIncludesDeliveryAndLeavesQueueBytesAlone",
        "authenticationRetryUsesNewMemoryTokenAndSameBody",
        "persistedSendingAndAttemptLimitCannotBeSentByAnotherSender",
        "lookupQuarantinesEveryChangedBodyAndPreservesReceiptHistory",
        "sendChecksPinnedBytesBeforeEligibilityAndTerminalStates",
        "unchangedAckRemainsConfirmedWithoutAnotherRequest",
        "pinnedMismatchPrecedesSendingQuarantineAndGlobalBusy",
        "changeDuringHttpCannotReturnCurrentAckAndKeepsOldReceipt",
        "failedBodyReadOrQuarantineWriteNeverExposesOldAck",
    },
    "org.nova508.ondevice.demo.LoopbackHttpTest": {
        "fixedLoopbackPostUsesOneConnectionAndNeverFollowsRedirects",
        "invalidPortAndHeaderInjectionAreRejectedWithoutOpeningAnything",
        "responseLimitAndClosedTokenFailSafely",
    },
    "org.nova508.ondevice.demo.DeliveryViewTest": {
        "receiptIsNotAReportOrNotificationConfirmation",
        "retryAndQuarantineAreDistinct",
        "chooserIncludesOnlyTheRequestedV02SessionOfAllowedOrigins",
        "changedBodyShowsOldReceiptAsHistoryOnly",
        "changedHistoryStaysSelectableWhenJsonOrSessionIsGone",
    },
    # 직접 촬영의 모델 선택과 세션 설정
    "org.nova508.ondevice.demo.DemoFlightTest": {
        "exactlyOneVerifiedRealModelPairIsReady",
        "missingEmptyOrAmbiguousFolderIsUnavailable",
        "wrongBytesWrongNameOrBrokenSidecarIsUnavailable",
        "standInSyntheticAndEventlessModelsAreRefused",
        "sessionIsOwnCaptureCameraFlightWithChosenOptions",
        "badgeNamesOwnCaptureAndMakesNoAccuracyClaim",
    },
    # 화면 값과 좌표 계산
    "org.nova508.ondevice.demo.DemoScreenTest": {
        "progressLineYieldsFramesTemperatureAndBattery",
        "endLineYieldsReasonFramesAndSession",
        "otherTextIsKeptAsANoteNotGuessed",
        "elapsedAndCountsAreFormattedForReading",
        "endReasonsReadAsPlainWords",
        "fpsNeedsTwoReadingsAndIgnoresStalledOrBackwardCounts",
        "frameFitsInsideTheViewWithoutCropping",
        "boxFollowsTheFrameAndStaysInsideIt",
        "eventRowsSayWhatWasFound",
        "noticesKeepTheScopeStatement",
        "e01KeepsScratchColorAndSingleTotal",
        "e02NamesBothClassesAndCountsTheCurrentFilteredFrame",
        "labelsGoToTheHighestScoresOnly",
    },
    "org.nova508.ondevice.demo.report.ReplayContractTest": {
        "acceptsMp4WithAbsentCameraTags",
        "acceptsJpegWithOneBundleOnePhotoAndNoRepeatedCountsInExplanation",
        "rejectsSourceOutsideDcim",
        "rejectsJpegDeviceMismatch",
        "rejectsMissingReplayObject",
        "rejectsWrongTimeBasis",
        "noPackAllowsPhotoEvidenceAndSendsAnExplicitMissingReason",
    },
}


def check_demo_activities(app: ET.Element, package: str) -> None:
    if app.get(A + "enabled", "true") != "true" or app.findall("activity-alias"):
        raise ValueError("demo application must be enabled without activity aliases")
    names, exported, launchers = [], [], []
    for activity in app.findall("activity"):
        name = activity.get(A + "name", "")
        if not name:
            raise ValueError("activity name is required")
        if name.startswith("."):
            name = package + name
        elif "." not in name:
            name = package + "." + name
        names.append(name)
        if activity.get(A + "exported") == "true":
            exported.append(name)
        filters = activity.findall("intent-filter")
        if name == DEMO_ACTIVITY:
            if activity.get(A + "enabled", "true") != "true":
                raise ValueError("demo activity must be enabled")
            for f in filters:
                actions = {e.get(A + "name") for e in f.findall("action")}
                categories = {e.get(A + "name") for e in f.findall("category")}
                if "android.intent.action.MAIN" in actions and "android.intent.category.LAUNCHER" in categories:
                    launchers.append(name)
        elif name not in PRIVATE_DEMO_ACTIVITIES or activity.get(A + "exported") != "false" or filters:
            raise ValueError("only known private dependency activities without entry points are allowed")
    own = [n for n in names if n.startswith("org.nova508.ondevice.")]
    if len(names) != len(set(names)) or own != [DEMO_ACTIVITY] or \
            exported != [DEMO_ACTIVITY] or launchers != [DEMO_ACTIVITY]:
        raise ValueError("demo must be the only own, exported and launcher activity")


def check_manifest(root: ET.Element, *, demo: bool) -> None:
    expected = "org.nova508.ondevice" + (".demo" if demo else "")
    if root.get("package") != expected:
        raise ValueError(f"applicationId must be {expected}")
    permissions = {p.get(A + "name") for p in root if p.tag.startswith("uses-permission")}
    if ("android.permission.INTERNET" in permissions) != demo:
        raise ValueError("INTERNET must exist only in demo")
    app = root.find("application")
    if app is None or app.get(A + "allowBackup") != "false":
        raise ValueError("backup must remain disabled")
    config = app.get(A + "networkSecurityConfig")
    if demo:
        if config != "@xml/demo_network_security_config" or app.get(A + "usesCleartextTraffic") == "true":
            raise ValueError("demo needs a scoped network security config")
        check_demo_activities(app, expected)
    elif config == "@xml/demo_network_security_config":
        raise ValueError("demo network config leaked into existing build")


def check_network_policy(root: ET.Element) -> None:
    if root.tag != "network-security-config" or [e.tag for e in root] != ["base-config", "domain-config"]:
        raise ValueError("unexpected network security rules")
    base, domain = list(root)
    if base.attrib != {"cleartextTrafficPermitted": "false"} or len(base):
        raise ValueError("base must deny cleartext")
    if domain.attrib != {"cleartextTrafficPermitted": "true"} or len(domain) != 1:
        raise ValueError("only one loopback cleartext rule is allowed")
    host = domain[0]
    if host.tag != "domain" or host.attrib != {"includeSubdomains": "false"} or \
            (host.text or "").strip() != "127.0.0.1" or len(host):
        raise ValueError("only exact 127.0.0.1 is allowed")


def check_unit_test_results(build_dir: Path) -> dict[str, int]:
    counts = {}
    common_cases = {}
    demo_methods = {name: set() for name in DEMO_SUITES}
    demo_specific = set()

    def is_demo_test(classname: str) -> bool:
        return classname.startswith("org.nova508.ondevice.demo.")

    for variant in ("debug", "demo"):
        paths = sorted((build_dir / f"test-results/test{variant.title()}UnitTest").glob("TEST-*.xml"))
        if not paths:
            raise ValueError(f"{variant}: missing unit-test XML results")
        cases = []
        for path in paths:
            root = ET.parse(path).getroot()
            if root.tag != "testsuite" or any(int(root.get(k, "0")) for k in ("failures", "errors", "skipped")):
                raise ValueError(f"{variant}: failed or skipped suite {path.name}")
            children = root.findall("testcase")
            if int(root.get("tests", "-1")) != len(children):
                raise ValueError(f"{variant}: inconsistent testcase count")
            for case in children:
                if any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
                    raise ValueError(f"{variant}: failed or skipped testcase")
                identity = (case.get("classname"), case.get("name"))
                if not all(identity) or identity in cases:
                    raise ValueError(f"{variant}: missing or duplicate testcase identity")
                cases.append(identity)
                if is_demo_test(identity[0]):
                    if variant != "demo":
                        raise ValueError("demo tests must not enter the debug suite")
                    demo_specific.add(identity)
                    if identity[0] in demo_methods:
                        demo_methods[identity[0]].add(identity[1])
        counts[variant] = len(cases)
        common_cases[variant] = {identity for identity in cases
                                 if not is_demo_test(identity[0]) and identity[0] not in DEBUG_ONLY_TEST_CLASSES}
        if variant == "demo" and any(identity[0] in DEBUG_ONLY_TEST_CLASSES for identity in cases):
            raise ValueError("debug-only tests must not enter demo")
    if counts["debug"] < 287 or any(not methods <= demo_methods[suite] for suite, methods in DEMO_SUITES.items()):
        raise ValueError("debug baseline 287 tests and all required demo test methods are required")
    if len(common_cases["debug"]) < 276 or common_cases["demo"] != common_cases["debug"]:
        raise ValueError("demo common testcases must match debug common testcases (baseline 276)")
    return {**counts, "demo_specific": len(demo_specific), "demo_common": len(common_cases["demo"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True, help="Gradle 빌드 결과 폴더(예: mobile/app/build)")
    args = parser.parse_args()
    for variant in ("debug", "release", "demo"):
        path = args.build_dir / f"intermediates/merged_manifests/{variant}/process{variant.title()}Manifest/AndroidManifest.xml"
        check_manifest(ET.parse(path).getroot(), demo=variant == "demo")
        print(f"{variant}: merged manifest OK")
    config = Path(__file__).parents[1] / "app/src/demo/res/xml/demo_network_security_config.xml"
    check_network_policy(ET.parse(config).getroot())
    print("cleartext: exact 127.0.0.1 only")
    print(f"unit-test XML: {check_unit_test_results(args.build_dir)}")


if __name__ == "__main__":
    main()
