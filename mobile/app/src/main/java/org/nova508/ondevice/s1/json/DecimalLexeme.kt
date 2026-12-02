package org.nova508.ondevice.s1.json

import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import java.math.BigInteger

/**
 * JSON 수 lexeme 의 정확한 십진 비교(Python `Decimal(lexeme)` 비교와 같은 결과). Double · BigDecimal(scale int32)을
 * 거치지 않으므로 지수가 커도 넘치지 않는다. 값 = sign × unscaled × 10^exponent.
 *
 * Python `Decimal` 은 지수가 약 2×10^18 를 넘으면 만들지 못한다(InvalidOperation). 그 근처는 정본 대조 자료가
 * 고정하지 않으므로 지수 자릿수가 [MAX_EXPONENT_DIGITS] 를 넘으면 앱 진단으로 거부한다(검증 규칙 수정 3, 보류).
 */
class DecimalLexeme private constructor(val negative: Boolean, val unscaled: BigInteger, val exponent: BigInteger) :
    Comparable<DecimalLexeme> {

    val isZero get() = unscaled.signum() == 0

    /** 0 이 아닐 때 최상위 자리의 10 지수(`adjusted()`). */
    private val adjusted: BigInteger get() = exponent + BigInteger.valueOf((unscaled.toString().length - 1).toLong())

    override fun compareTo(other: DecimalLexeme): Int {
        val sa = if (isZero) 0 else if (negative) -1 else 1
        val sb = if (other.isZero) 0 else if (other.negative) -1 else 1
        if (sa != sb) return sa.compareTo(sb)
        if (sa == 0) return 0
        val mag = compareMagnitude(other)
        return if (sa > 0) mag else -mag
    }

    private fun compareMagnitude(o: DecimalLexeme): Int {
        val c = adjusted.compareTo(o.adjusted)
        if (c != 0) return c
        // 최상위 자리가 같다: 자릿수 문자열을 오른쪽 0 으로 맞춰 비교한다.
        val a = unscaled.toString().trimEnd('0')
        val b = o.unscaled.toString().trimEnd('0')
        val n = maxOf(a.length, b.length)
        return a.padEnd(n, '0').compareTo(b.padEnd(n, '0'))
    }

    override fun equals(other: Any?) = other is DecimalLexeme && compareTo(other) == 0
    override fun hashCode() = 0

    companion object {
        const val MAX_EXPONENT_DIGITS = 17
        private val NUMBER = Regex("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?")

        fun of(lexeme: String): DecimalLexeme {
            val m = NUMBER.matchEntire(lexeme) ?: throw IllegalArgumentException("JSON number lexeme 아님: $lexeme")
            val negative = lexeme.startsWith("-")
            val intPart = m.groupValues[1]
            val frac = m.groupValues[2].removePrefix(".")
            val expText = m.groupValues[3].drop(1)
            var exp = BigInteger.ZERO
            if (expText.isNotEmpty()) {
                val digits = expText.trimStart('+', '-').trimStart('0')
                if (digits.length > MAX_EXPONENT_DIGITS) {
                    throw S1CFailure(S1C.NUMBER_EXPONENT, "exponent with ${digits.length} digits")
                }
                exp = BigInteger(expText.removePrefix("+"))
            }
            val unscaled = BigInteger(intPart + frac)
            return DecimalLexeme(negative, unscaled, exp - BigInteger.valueOf(frac.length.toLong()))
        }

        val ZERO = of("0")
        val ONE = of("1")
        val MINUS_HALF = of("-0.5")
    }
}
