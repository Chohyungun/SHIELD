package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr

/**
 * 앱 신뢰 pin(미니스펙 §3-5 · §6-2). assets 밖에서 들어온 pin 은 받지 않는다.
 * bundle_pin 은 지식 모듈 e473163 `release_pins.json` 의 `e01-phone` 항목에서 왔고 게이트 S1 1116 지식 모듈 판정(2026-11-16)으로
 * 고정됐다. [BUNDLE_MANIFEST_SHA256] = D `expected_manifest_sha256` = L `bundle_pin.manifest_sha256` = 앱 묶음
 * `manifest.json` 바이트의 sha256(판정 §3 의 `S1Pins.MANIFEST_SHA256`). class_map_pin 은 1116a 맵 상수(서버 e93faa6 사본)와
 * 같고, 맵 파일 sha 대조의 주체는 C admission 이다(판정 X-1).
 * generation_pin · retrieval_pin · fixture_pin(목록 sha)과 언어모델 앱 assets sha 는 검증 규칙 단계 B(2026-11-16)의 "S1 L pin(E01 앱)" 표
 * 값이다(검증 규칙). fixture_pin 의 `case_id` 는 요청마다 stub 선택 결과로 채운다(L `app_constants.json` 의 null 자리).
 * 계약 schema sha 는 한 곳([ContractSchema.load] 의 고정 표)에만 둔다(assets `s1/contracts/` 도 그 표로 대조한다).
 */
object S1Pins {
    const val BUNDLE_KNOWLEDGE_VERSION = "SYN-S1-20261116-v1-e01-phone"
    const val BUNDLE_MANIFEST_SHA256 = "07c7e9dcb0970e8d63924a4764557d840e04d54998ef1b5a39cc5085fc5e4d91"
    const val APPROVAL_POLICY_REF = "SYN-S1-1116-fixture-approval-v1"
    const val PURPOSE = "phone_distribution"
    const val CLASS_MAP_NAME = "e01-scratch-nc1-v1"
    const val CLASS_MAP_FILE_SHA256 = "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c"

    val bundlePin: JObj = J.obj(
        "manifest_sha256" to JStr(BUNDLE_MANIFEST_SHA256),
        "approval_policy_ref" to JStr(APPROVAL_POLICY_REF),
        "purpose" to JStr(PURPOSE),
        "allow_synthetic" to JBool(true),
    )

    val classMapPin: JObj = J.obj("name" to JStr(CLASS_MAP_NAME), "file_sha256" to JStr(CLASS_MAP_FILE_SHA256))

    // ---- L 단계 B 게이트 표(S1 L pin, E01 앱) ----
    const val STUB_SET_SHA256 = "47accf1d29685f6b6e8eaa0bc6009dc936ec3c881a65e0831337ddca14d2cecf"
    const val APP_CONSTANTS_SHA256 = "172787dd03e07ad1bb81e5866f62429c2426c8ff36f17921d8421b798330c6db"
    const val POLICY_SHA256 = "2f8adaa85fa789a1ec2b4ff7f90f87ee2a9d583d45096dd6c564cbe14710ee14"
    const val SUPPORT_LEDGER_SHA256 = "bf2a614d494013f5d3671c062cffe4a10ef0debdb62a010f2e9c0f319a4e1cf5"
    const val RETRIEVAL_CONFIG_SHA256 = "0be0c8df7ae63752d4dd77e7ff34f114c63b702915a90c8a114751185608e12a"
    const val STUB_PROFILE = "e01_phone_demo"

    // ---- 2단계 조합(로더 v2 · 코어 r2 · 레코드 v0.3)의 신뢰값. 언어모델 a5b1146 `core_profile_pin.json` · 4판 `app_e01/app_constants.json` 과 시험으로 대조한다. ----
    /** 지식 모듈 a417f47 `loader_profile_pin.json` 바이트의 sha256(L 코어 pin 의 `loader.pin_sha256`). */
    const val LOADER_PROFILE_PIN_SHA256 = "d95d38840fa0be57ec851dcae8e957a987d3328096f4a7d3eef8f2a24cd1320a"
    /** D 배포 커밋(L 코어 pin 의 `loader.release_commit`). */
    const val LOADER_RELEASE_COMMIT = "a417f47198d5d6acb7dbfddf6c07528d4ce46371"
    /** 출처 문자열(`scope_authority`)이 들어간 조회 설정의 해시. */
    const val RETRIEVAL_CONFIG_SHA256_R2 = "b684cc807d2b491749b7a0ef0b7f2cfd77beb633e895bbd690e8ddc6e0b6424a"
    /** L 4판 `app_e01/app_constants.json` 의 sha256(조회 pin 만 다르다). */
    const val APP_CONSTANTS_SHA256_R2 = "167166b50c26bf934586194c02b70339e400cca3d2a2f85ca5ebc1be86308369"


    val generationPin: JObj get() = generationPin(POLICY_SHA256, SUPPORT_LEDGER_SHA256)
    val retrievalPin: JObj get() = retrievalPin(RETRIEVAL_CONFIG_SHA256)

    /** 요청 하나의 신뢰 pin 다섯: fixture_pin 의 case_id 만 선택 결과로 바뀐다. */
    fun trusted(caseId: String) = TrustedPins(bundlePin, classMapPin, generationPin, retrievalPin, fixturePin(STUB_SET_SHA256, caseId))

    /** 조합의 조회 설정 해시를 넣은 신뢰 pin 다섯([org.nova508.ondevice.s1.app.ActiveContract.pins]). */
    fun trusted(caseId: String, retrievalConfigSha256: String) =
        TrustedPins(bundlePin, classMapPin, generationPin, retrievalPin(retrievalConfigSha256), fixturePin(STUB_SET_SHA256, caseId))

    fun retrievalPin(configSha256: String) = J.obj(
        "schema" to JStr(S1Versions.RETRIEVAL),
        "config_sha256" to JStr(configSha256),
        "common_concepts" to JArr(listOf(JStr("GEN"))),
    )

    fun generationPin(policySha256: String, supportLedgerSha256: String) = J.obj(
        "schema" to JStr(S1Versions.POLICY),
        "policy_sha256" to JStr(policySha256),
        "support_ledger_sha256" to JStr(supportLedgerSha256),
    )

    fun fixturePin(manifestSha256: String, caseId: String) =
        J.obj("manifest_sha256" to JStr(manifestSha256), "case_id" to JStr(caseId))
}

/** 신뢰 pin 다섯 묶음. 키 이름은 [PhoneContract.PIN_NAMES]. */
class TrustedPins(val bundle: JObj, val classMap: JObj, val generation: JObj, val retrieval: JObj, val fixture: JObj) {
    fun asJson(): JObj = J.obj(
        "bundle_pin" to bundle, "class_map_pin" to classMap, "generation_pin" to generation,
        "retrieval_pin" to retrieval, "fixture_pin" to fixture,
    )

    companion object {
        fun from(obj: JObj): TrustedPins {
            require(obj.keys == PhoneContract.PIN_NAMES.toSet()) { "pin 키 다섯이 필요하다" }
            return TrustedPins(
                obj["bundle_pin"] as JObj, obj["class_map_pin"] as JObj, obj["generation_pin"] as JObj,
                obj["retrieval_pin"] as JObj, obj["fixture_pin"] as JObj,
            )
        }
    }
}
