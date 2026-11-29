package org.nova508.ondevice.s1.app

/** 저장소별 시작 복구 순서. 호출자는 실제 DB 전환과 파일 목록 조회를 제공한다. */
class StartupRecovery {
    private val recovered = HashSet<String>()
    @Synchronized fun recover(key: String, abandon: () -> Int, orphans: () -> List<String>, temps: () -> List<String>, note: (String, String) -> Unit) {
        if (key in recovered) return
        note("abandoned", abandon().toString())
        note("orphan_blobs", orphans().joinToString(","))
        note("leftover_temps", temps().joinToString(","))
        recovered += key
    }
}
