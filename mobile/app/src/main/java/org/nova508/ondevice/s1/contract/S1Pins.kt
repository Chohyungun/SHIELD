package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr

/**
 * 세션 시작 검사에서 자산 바이트의 SHA-256을 앱 코드에 고정한 값과 대조한다.
 * 묶음 `manifest.json`의 기대 해시와 승인 정책은 `release_pins.json`의 `e01-phone` 릴리스 값을 따른다.
 * 자산 출처는 `mobile/contracts/s1/asset_provenance/`에 기록했다. 맵 파일은 서버 등록 YAML의 사본이다.
 * 세션 시작 때 파일 해시를 먼저 검사한 뒤 맵 이름과 묶음의 맵 지문을 확인한다.
 * 스키마 해시는 [ContractSchema.load]에서 관리한다. `fixture_pin.case_id`는 요청마다 stub 선택 결과로 채운다.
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

    // E01 앱의 언어모델 자산과 설정
    const val STUB_SET_SHA256 = "47accf1d29685f6b6e8eaa0bc6009dc936ec3c881a65e0831337ddca14d2cecf"
    const val APP_CONSTANTS_SHA256 = "172787dd03e07ad1bb81e5866f62429c2426c8ff36f17921d8421b798330c6db"
    const val POLICY_SHA256 = "2f8adaa85fa789a1ec2b4ff7f90f87ee2a9d583d45096dd6c564cbe14710ee14"
    const val SUPPORT_LEDGER_SHA256 = "bf2a614d494013f5d3671c062cffe4a10ef0debdb62a010f2e9c0f319a4e1cf5"
    const val RETRIEVAL_CONFIG_SHA256 = "0be0c8df7ae63752d4dd77e7ff34f114c63b702915a90c8a114751185608e12a"
    const val STUB_PROFILE = "e01_phone_demo"

    // 로더 v2, 코어 r2, 레코드 v0.3 조합의 pin
    /** `loader_profile_pin.json` 바이트의 SHA-256. 코어 pin의 `loader.pin_sha256`과 일치해야 한다. */
    const val LOADER_PROFILE_PIN_SHA256 = "d95d38840fa0be57ec851dcae8e957a987d3328096f4a7d3eef8f2a24cd1320a"
    /** 지식 로더 배포 커밋(언어모델 코어 pin 의 `loader.release_commit`). */
    const val LOADER_RELEASE_COMMIT = "a417f47198d5d6acb7dbfddf6c07528d4ce46371"
    /** 출처 문자열(`scope_authority`)이 들어간 조회 설정의 해시. */
    const val RETRIEVAL_CONFIG_SHA256_R2 = "b684cc807d2b491749b7a0ef0b7f2cfd77beb633e895bbd690e8ddc6e0b6424a"
    /** 조회 pin을 바꾼 `app_e01/app_constants.json` 판 4의 SHA-256. */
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
