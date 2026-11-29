package org.nova508.ondevice.s1.android

import android.content.Context
import android.view.View
import android.widget.FrameLayout
import android.widget.ScrollView

/** 새 화면은 새 스크롤 영역으로 연다. 이전 위치·fling·입력 포커스를 넘기지 않는다. */
class ScreenContent(context: Context) : FrameLayout(context) {
    fun replace(content: View) {
        removeAllViews()
        val scroll = ScrollView(context).apply {
            isFocusableInTouchMode = true
            addView(content)
        }
        addView(scroll, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        // 첫 EditText의 자동 포커스가 최초 layout에서 본문을 아래로 옮기지 않게 한다.
        // 사용자가 누른 뒤의 입력·포커스 이동은 ScrollView의 기본 동작을 따른다.
        scroll.requestFocus()
    }
}
