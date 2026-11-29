package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.Hex
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

/**
 * 내용 주소 파일(미니스펙 §9-3): `<dir>/<sha256>`. 쓰기는 같은 폴더의 임시 파일 → `FileDescriptor.sync()` → rename 이다.
 * 이미 있으면 다시 읽어 sha 를 확인한 뒤 재사용하고, 다르면 [IOException](덮어쓰지 않는다). 자동 삭제는 없다 — 고아 파일은
 * [orphans] 로 목록만 낸다(§9-4). `java.io` 만 써서 JVM 에서 시험한다. fsync · rename 의 기기 내구성은 에뮬레이터 확인 항목이다.
 */
class BlobFiles(private val dir: File) {
    private fun target(sha: String): File {
        require(Hex.SHA256_RE.matches(sha)) { "blob name must be a sha256" }
        return File(dir, sha)
    }

    fun put(raw: ByteArray): String {
        val sha = Hex.sha256(raw)
        val t = target(sha)
        if (t.exists()) {
            if (Hex.sha256(t.readBytes()) != sha) throw IOException("existing blob $sha differs from its name")
            return sha
        }
        if (!dir.isDirectory && !dir.mkdirs() && !dir.isDirectory) throw IOException("blob folder")
        val tmp = File(dir, ".tmp-$sha-${System.nanoTime()}")
        try {
            FileOutputStream(tmp).use { out ->
                out.write(raw)
                out.flush()
                out.fd.sync()
            }
            if (!tmp.renameTo(t)) {
                // 다른 작업이 먼저 같은 내용을 썼으면 그 파일을 확인해 재사용한다.
                if (!(t.exists() && Hex.sha256(t.readBytes()) == sha)) throw IOException("rename failed for $sha")
            }
        } finally {
            if (tmp.exists()) tmp.delete()
        }
        return sha
    }

    fun read(sha: String): ByteArray? = target(sha).takeIf { it.isFile }?.readBytes()

    /** [known] 에 없는 blob 이름(지우지 않는다). 임시 파일 이름도 따로 낸다. */
    fun orphans(known: Set<String>): List<String> =
        (dir.list() ?: emptyArray()).filter { !it.startsWith(".tmp-") && it !in known }.sorted()

    fun leftoverTemps(): List<String> = (dir.list() ?: emptyArray()).filter { it.startsWith(".tmp-") }.sorted()
}
