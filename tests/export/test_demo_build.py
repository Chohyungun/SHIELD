"""데모 전용 빌드의 네트워크 경계와 병합 매니페스트 검사기의 음성 대조."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from mobile.tools.demo_build_check import check_manifest, check_network_policy

SRC = Path("mobile/app/src")
A = "{http://schemas.android.com/apk/res/android}"


def merged(demo=False, internet=False, package=None):
    return ET.fromstring(f'''<manifest xmlns:android="http://schemas.android.com/apk/res/android"
      package="{package or ('org.nova508.ondevice.demo' if demo else 'org.nova508.ondevice')}">
      {'<uses-permission android:name="android.permission.INTERNET"/>' if internet else ''}
      <application android:allowBackup="false"
        {('android:networkSecurityConfig="@xml/demo_network_security_config"' if demo else '')}>
        <activity android:name="org.nova508.ondevice.{'demo.DemoActivity' if demo else 'MainActivity'}"
          android:exported="true"><intent-filter>
          <action android:name="android.intent.action.MAIN"/>
          <category android:name="android.intent.category.LAUNCHER"/>
        </intent-filter></activity>
      </application></manifest>''')


def test_manifest_checker_catches_network_leaks_and_shared_identity():
    check_manifest(merged(), demo=False)
    check_manifest(merged(demo=True, internet=True), demo=True)
    with pytest.raises(ValueError, match="INTERNET"):
        check_manifest(merged(internet=True), demo=False)
    with pytest.raises(ValueError, match="INTERNET"):
        check_manifest(merged(demo=True), demo=True)
    with pytest.raises(ValueError, match="applicationId"):
        check_manifest(merged(demo=True, internet=True, package="org.nova508.ondevice"), demo=True)


def test_only_demo_source_manifest_adds_internet():
    for variant in ("main", "debug", "release"):
        p = SRC / variant / "AndroidManifest.xml"
        if p.exists():
            assert not any(e.get(A + "name") == "android.permission.INTERNET"
                           for e in ET.parse(p).getroot().findall("uses-permission"))
    root = ET.parse(SRC / "demo/AndroidManifest.xml").getroot()
    assert any(e.get(A + "name") == "android.permission.INTERNET" for e in root.findall("uses-permission"))
    build = Path("mobile/app/build.gradle.kts").read_text()
    assert 'applicationIdSuffix = ".demo"' in build
    assert 'create("demo")' in build


def test_cleartext_policy_is_exactly_loopback_and_rejects_broader_rules():
    text = (SRC / "demo/res/xml/demo_network_security_config.xml").read_text()
    check_network_policy(ET.fromstring(text))
    for bad in (text.replace("127.0.0.1", "example.com"),
                text.replace('includeSubdomains="false"', 'includeSubdomains="true"'),
                text.replace('<base-config cleartextTrafficPermitted="false"',
                             '<base-config cleartextTrafficPermitted="true"')):
        with pytest.raises(ValueError):
            check_network_policy(ET.fromstring(bad))


def test_demo_removes_old_launchers_and_keeps_report_activity_private():
    root = ET.parse(SRC / "demo/AndroidManifest.xml").getroot()
    tools = "{http://schemas.android.com/tools}node"
    activities = root.findall("application/activity")
    removed = {a.get(A + "name") for a in activities if a.get(tools) == "remove"}
    assert {".MainActivity", ".s1.android.AnalysisActivity"} <= removed
    active = {a.get(A + "name"): a for a in activities if a.get(tools) != "remove"}
    assert set(active) == {".demo.DemoActivity", ".demo.report.ReportActivity"}
    report = active[".demo.report.ReportActivity"]
    assert report.get(A + "exported") == "false"
    assert report.find("intent-filter") is None


def activity(root, name, exported="false", tag="activity"):
    attrs = {A + "name": name}
    if exported is not None:
        attrs[A + "exported"] = exported
    return ET.SubElement(root.find("application"), tag, attrs)


def launcher(component):
    f = ET.SubElement(component, "intent-filter")
    ET.SubElement(f, "action", {A + "name": "android.intent.action.MAIN"})
    ET.SubElement(f, "category", {A + "name": "android.intent.category.LAUNCHER"})


def test_private_dependency_activity_does_not_open_an_entry_point():
    root = merged(demo=True, internet=True)
    activity(root, "com.google.android.play.core.common.PlayCoreDialogWrapperActivity")
    check_manifest(root, demo=True)


@pytest.mark.parametrize("name,exported,entry", [
    ("org.nova508.ondevice.MainActivity", "false", False),
    ("org.nova508.ondevice.s1.android.AnalysisActivity", "false", False),
    ("com.google.android.play.core.common.PlayCoreDialogWrapperActivity", "true", False),
    ("com.example.ExternalActivity", None, False),
    ("com.example.ExternalActivity", "false", True),
])
def test_own_activity_exported_dependency_and_dependency_launcher_are_rejected(name, exported, entry):
    root = merged(demo=True, internet=True)
    added = activity(root, name, exported)
    if entry:
        launcher(added)
    with pytest.raises(ValueError):
        check_manifest(root, demo=True)


@pytest.mark.parametrize("tag", ["activity", "activity-alias"])
def test_added_aliases_and_duplicate_demo_activity_are_rejected(tag):
    root = merged(demo=True, internet=True)
    added = activity(root, "org.nova508.ondevice.demo.DemoActivity", "true", tag)
    launcher(added)
    with pytest.raises(ValueError):
        check_manifest(root, demo=True)


@pytest.mark.parametrize("mutation", ["unexported", "no_main", "no_launcher", "disabled"])
def test_demo_must_remain_the_enabled_exported_launcher(mutation):
    root = merged(demo=True, internet=True)
    demo = root.find("application/activity")
    if mutation == "unexported":
        demo.set(A + "exported", "false")
    elif mutation == "disabled":
        demo.set(A + "enabled", "false")
    else:
        f = demo.find("intent-filter")
        f.remove(f.find("action" if mutation == "no_main" else "category"))
    with pytest.raises(ValueError):
        check_manifest(root, demo=True)


def test_demo_variants_use_supported_scoped_apis_without_global_test_changes():
    build = Path("mobile/app/build.gradle.kts").read_text()
    assert 'beforeVariants(selector().withBuildType("demo"))' in build
    assert 'hostTests.getValue(HostTestBuilder.UNIT_TEST_TYPE).enable = true' in build
    assert 'onVariants(selector().withBuildType("demo"))' in build
    assert 'addStaticSourceDirectory(' in build
    assert "sourceSets" not in build
    assert "testBuildType =" not in build
    assert 'testReleaseUnitTest' not in Path("mobile/DEMO.md").read_text()
    assert "android.sourceset.disallowProvider" not in Path("mobile/gradle.properties").read_text()
