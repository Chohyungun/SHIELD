package org.nova508.ondevice.s1.app

import java.io.File

/** 검사 경로와 프로세스 내 동시 진입 경계. */
class ProbeStorage(private val files: File, private val databases: File) {
    fun database(name: String): File {
        require(name in setOf("event_queue.db", "s1_analysis.db"))
        return File(databases, "s1_host_" + name)
    }
    val filesRoot: File get() = File(files, "s1/host-store")
    val blobs: File get() = File(filesRoot, "s1/blobs")
    val restart: File get() = File(filesRoot, "s1/restart.json")
}

object ProbeLease { val owners = ProbeOwners() }
