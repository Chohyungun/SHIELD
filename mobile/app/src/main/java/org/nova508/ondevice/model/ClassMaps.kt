package org.nova508.ondevice.model

/**
 * 서버에 등록한 `server/class_maps/` YAML의 행 순서로 사건의 `class_index`와 `category_id`를 연결한다.
 * S1 시작 검사에서는 앱에 넣은 맵 사본의 SHA-256을 먼저 대조하고, 맵 이름과 등록 지문을 확인한다.
 * 새 맵으로 사건을 만들려면 서버에 먼저 등록한다. M507의 `m507-scratch-nc1`처럼 미등록인 맵은 측정에만 쓴다.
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
    // E02 v2 자료를 조립할 때 생성한 classes.yaml의 SHA-256.
    private const val E02_CLASSES_SHA256 = "8705d93abbe211a0ffb2e3d08b7b5bfbd4ec7f3e5d592397e5fa2f56461e9376"

    val E01_SCRATCH_NC1_V1 = ClassMap(
        "e01-scratch-nc1-v1", listOf(302),
        "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c",
    )
    val SYNTH_CMAP_0 = ClassMap(
        "synth-cmap-0", (9000..9007).toList(),
        "df33aca11aaa4a8ffa350ed300ee8f6a69119c5e3ddf90b7601717905222c0d2",
    )
    val E02_SCRATCH_FLAKING_NC2_V1 = ClassMap(
        "e02-scratch-flaking-nc2-v1", listOf(302, 303), E02_CLASSES_SHA256,
    )
    val REGISTERED: List<ClassMap> = listOf(E01_SCRATCH_NC1_V1, SYNTH_CMAP_0) +
        listOfNotNull(E02_SCRATCH_FLAKING_NC2_V1.takeIf { it.fileSha256.isNotEmpty() })

    fun lookup(version: String): ClassMap? = REGISTERED.firstOrNull { it.version == version }
}
