package org.nova508.ondevice.model

/**
 * 서버(E) 등록 클래스 맵 — 사건 v0.2 의 `class_index` ↔ `category_id` 쌍을 만드는 유일한 곳.
 * 표는 E 등록 파일(e93faa6 `server/class_maps/` 의 yaml)에서 옮긴 상수다. JVM 시험(ClassMapTest)이 E 파일 사본의
 * sha256 을 먼저 대조하고 행을 읽어 이 상수와 같은지 본다.
 * 여기 없는 맵(예: M507 `m507-scratch-nc1`)은 사건을 만들지 않는다. 등록은 E 변경 + 게이트 몫이다.
 */
data class ClassMap(val version: String, val categoryIds: List<Int>, val fileSha256: String) {
    val nc: Int get() = categoryIds.size

    /** det index → category_id. 범위 밖이면 거부. */
    fun categoryOf(classIndex: Int): Int {
        require(classIndex in categoryIds.indices) { "class_index $classIndex outside $version (nc $nc)" }
        return categoryIds[classIndex]
    }
}

object ClassMaps {
    val E01_SCRATCH_NC1_V1 = ClassMap(
        "e01-scratch-nc1-v1", listOf(302),
        "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c",
    )
    val SYNTH_CMAP_0 = ClassMap(
        "synth-cmap-0", (9000..9007).toList(),
        "3a21313373446370ba3c5d6d84c7872bfedc8f4f87f2781fd23689bddef4bf63",
    )
    val REGISTERED: List<ClassMap> = listOf(E01_SCRATCH_NC1_V1, SYNTH_CMAP_0)

    fun lookup(version: String): ClassMap? = REGISTERED.firstOrNull { it.version == version }
}
