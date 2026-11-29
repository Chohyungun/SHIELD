package org.nova508.ondevice.s1.knowledge

/** wire v1과 별개인 실행 의미. 이전 부분집합은 자동 fallback 없이 명시적으로 보존한다. */
enum class KnowledgeProfile {
    LEGACY,
    LOADER_V2;

    fun checkedTime(value: String) {
        when (this) {
            LEGACY -> PyIsoTime.checked(value)
            LOADER_V2 -> ReviewTimeV2.checked(value)
        }
    }

    companion object {
        const val LOADER = "nova508.knowledge-loader.v2"
        const val READER = "nova508.s1.json-reader.v1"
        const val TIME = "nova508.knowledge-review-time.rfc3339.v1"
    }
}
