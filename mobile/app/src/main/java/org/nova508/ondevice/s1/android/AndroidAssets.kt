package org.nova508.ondevice.s1.android

import android.content.res.AssetManager
import org.nova508.ondevice.s1.app.AssetSource
import java.io.InputStream

class AndroidAssets(private val assets: AssetManager) : AssetSource {
    override fun list(dir: String): List<String> = assets.list(dir)?.toList() ?: emptyList()
    override fun open(path: String): InputStream = assets.open(path, AssetManager.ACCESS_STREAMING)
}
