package org.nova508.ondevice.demo

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.LayerDrawable
import android.graphics.drawable.RippleDrawable
import android.graphics.drawable.StateListDrawable
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.RadioButton
import android.widget.TextView

/** 시연 화면의 색. 발표 자료와 같은 값이다. */
internal object DemoPalette {
    const val INK = 0xFF1F2A44.toInt()
    const val ACCENT = 0xFFC0461E.toInt()
    const val FLAKING = 0xFF1557A5.toInt()
    const val GREY = 0xFF6B7486.toInt()
    const val LINE = 0xFFE3E6EC.toInt()
    const val PALE = 0xFFF4F5F8.toInt()
    const val TINT = 0xFFFBECE6.toInt()
    const val WHITE = 0xFFFFFFFF.toInt()
    const val OFF = 0xFFB4BAC6.toInt()
}

/** 시연 화면이 쓰는 단추 · 선택 · 입력 칸의 모양. 그림 파일 없이 코드로 그린 도형만 쓴다. */
internal class DemoUi(private val context: Context) {
    private val density = context.resources.displayMetrics.density
    fun dp(v: Float): Int = (v * density + 0.5f).toInt()

    private val enabled = intArrayOf(android.R.attr.state_enabled)
    private val disabled = intArrayOf(-android.R.attr.state_enabled)
    private val checked = intArrayOf(android.R.attr.state_checked)
    private val focused = intArrayOf(android.R.attr.state_focused)
    private val activated = intArrayOf(android.R.attr.state_activated)

    fun fill(color: Int, radius: Float = 6f): GradientDrawable = GradientDrawable().apply {
        setColor(color)
        cornerRadius = radius * density
    }

    fun outline(fill: Int, stroke: Int, radius: Float = 6f, width: Float = 1f): GradientDrawable = fill(fill, radius).apply {
        setStroke(dp(width).coerceAtLeast(1), stroke)
    }

    private fun pressable(content: Drawable, mask: Drawable, ripple: Int) =
        RippleDrawable(ColorStateList.valueOf(ripple), content, mask)

    private fun plain(button: Button, label: String, size: Float) = button.apply {
        text = label
        isAllCaps = false
        stateListAnimator = null
        elevation = 0f
        minHeight = 0
        minimumHeight = 0
        minWidth = 0
        minimumWidth = 0
        textSize = size
        gravity = Gravity.CENTER
        includeFontPadding = false
    }

    /** 화면에 하나뿐인 주 단추. 시작은 강조색, 정지는 남색으로 바꿔 끼운다. */
    fun primary(label: String): Button = plain(Button(context), label, 17f).apply {
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(ColorStateList(arrayOf(disabled, enabled), intArrayOf(DemoPalette.GREY, DemoPalette.WHITE)))
        setPadding(dp(16f), 0, dp(16f), 0)
        paint(this, DemoPalette.ACCENT)
    }

    fun paint(button: Button, color: Int) {
        val states = StateListDrawable().apply {
            addState(disabled, fill(DemoPalette.LINE))
            addState(enabled, fill(color))
        }
        button.background = pressable(states, fill(DemoPalette.WHITE), 0x33FFFFFF)
    }

    fun outlined(label: String, small: Boolean = false): Button = plain(Button(context), label, if (small) 13f else 15f).apply {
        if (!small) typeface = Typeface.DEFAULT_BOLD
        setTextColor(ColorStateList(arrayOf(disabled, enabled), intArrayOf(DemoPalette.OFF, DemoPalette.INK)))
        setPadding(dp(if (small) 12f else 18f), 0, dp(if (small) 12f else 18f), 0)
        val states = StateListDrawable().apply {
            addState(disabled, outline(DemoPalette.WHITE, DemoPalette.LINE))
            addState(enabled, outline(DemoPalette.WHITE, if (small) DemoPalette.OFF else DemoPalette.INK, width = if (small) 1f else 1.5f))
        }
        background = pressable(states, fill(DemoPalette.WHITE), 0x221F2A44)
    }

    fun quiet(label: String): Button = plain(Button(context), label, 15f).apply {
        setTextColor(ColorStateList(arrayOf(disabled, enabled), intArrayOf(DemoPalette.OFF, DemoPalette.INK)))
        setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
        background = pressable(ColorDrawable(0), fill(DemoPalette.WHITE), 0x221F2A44)
    }

    /** 선택의 상태를 단추의 글자와 채움으로 함께 표시한다. */
    fun chip(label: String, on: Boolean): CheckBox = CheckBox(context).apply {
        text = DemoFormat.chip(label, on)
        isChecked = on
        setOnCheckedChangeListener { button, checked -> button.text = DemoFormat.chip(label, checked) }
        isSaveEnabled = false
        buttonDrawable = null
        textSize = 14f
        gravity = Gravity.CENTER
        includeFontPadding = false
        minHeight = 0
        minimumHeight = 0
        minWidth = 0
        minimumWidth = 0
        setPadding(dp(14f), 0, dp(14f), 0)
        setTextColor(ColorStateList(arrayOf(checked, intArrayOf()), intArrayOf(DemoPalette.WHITE, DemoPalette.GREY)))
        background = StateListDrawable().apply {
            addState(checked, fill(DemoPalette.INK))
            addState(intArrayOf(), outline(DemoPalette.WHITE, DemoPalette.OFF, width = 1f))
        }
    }

    /** 입력 고르기. 고른 쪽 아래에 강조색 줄을 긋는다. */
    fun tab(label: String): RadioButton = RadioButton(context).apply {
        text = label
        isSaveEnabled = false
        buttonDrawable = null
        textSize = 15f
        gravity = Gravity.CENTER
        includeFontPadding = false
        minHeight = 0
        minimumHeight = 0
        minWidth = 0
        minimumWidth = 0
        setPadding(dp(12f), 0, dp(12f), 0)
        setTextColor(ColorStateList(arrayOf(checked, intArrayOf()), intArrayOf(DemoPalette.INK, DemoPalette.GREY)))
        background = StateListDrawable().apply {
            addState(checked, LayerDrawable(arrayOf(ColorDrawable(DemoPalette.ACCENT), ColorDrawable(DemoPalette.WHITE))).apply {
                setLayerInset(1, 0, 0, 0, dp(2.5f))
            })
            addState(intArrayOf(), ColorDrawable(DemoPalette.WHITE))
        }
    }

    fun field(input: EditText, hintText: String) = input.apply {
        hint = hintText
        textSize = 16f
        setTextColor(DemoPalette.INK)
        setHintTextColor(DemoPalette.OFF)
        setPadding(dp(12f), dp(12f), dp(12f), dp(12f))
        background = StateListDrawable().apply {
            addState(focused, outline(DemoPalette.WHITE, DemoPalette.INK, width = 1.5f))
            addState(intArrayOf(), outline(DemoPalette.WHITE, DemoPalette.LINE, width = 1.5f))
        }
    }

    fun text(value: String, size: Float, color: Int, bold: Boolean = false): TextView = TextView(context).apply {
        text = value
        textSize = size
        setTextColor(color)
        if (bold) typeface = Typeface.DEFAULT_BOLD
    }

    fun hairline(): View = View(context).apply { setBackgroundColor(DemoPalette.LINE) }

    /** 고른 줄은 옅은 강조 바탕에 왼쪽 줄을 긋는다. */
    fun rowBackground(): Drawable = StateListDrawable().apply {
        addState(activated, LayerDrawable(arrayOf(ColorDrawable(DemoPalette.ACCENT), ColorDrawable(DemoPalette.TINT))).apply {
            setLayerInset(1, dp(3f), 0, 0, 0)
        })
        addState(intArrayOf(), ColorDrawable(DemoPalette.WHITE))
    }
}
