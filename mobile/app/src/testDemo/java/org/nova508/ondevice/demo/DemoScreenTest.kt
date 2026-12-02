package org.nova508.ondevice.demo

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.nova508.ondevice.demo.delivery.DemoEventChoice
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.session.sessionStopReason

/** 상태 줄 해석, 표시 형식, 화면에 맞춘 좌표 계산을 시험한다. */
class DemoScreenTest {
    @Test fun demoWarnsAtThreeAndStopsAtFourWhileMainStillStopsAtThree() {
        val severe = JSONObject().put("thermal_status", 3).put("battery_temp_c", 37.8)
        val critical = JSONObject().put("thermal_status", 4).put("battery_temp_c", 37.8)
        assertNull(sessionStopReason(false, severe, 1.0, 0.0, DemoThermal.STOP_STATUS))
        assertEquals("safety_stop", sessionStopReason(false, critical, 1.0, 0.0, DemoThermal.STOP_STATUS))
        assertEquals("safety_stop", sessionStopReason(false, severe, 1.0, 0.0))
        assertNull(DemoThermal.warning(JSONObject().put("thermal_status", 2)))
        assertEquals("폰 발열 높음 — 잠시 쉬었다 찍기", DemoThermal.warning(severe))
        assertEquals("보호 정지: 폰 발열(단계 4)", DemoThermal.stopDetail(critical))
    }

    @Test fun hotStartIsBlockedAtFourOrFortyFiveDegrees() {
        assertFalse(DemoThermal.blocksStart(JSONObject().put("thermal_status", 3).put("battery_temp_c", 44.9)))
        assertTrue(DemoThermal.blocksStart(JSONObject().put("thermal_status", 4).put("battery_temp_c", 37.8)))
        val hotBattery = JSONObject().put("thermal_status", 0).put("battery_temp_c", 45.0)
        assertTrue(DemoThermal.blocksStart(hotBattery))
        assertEquals("보호 정지: 배터리 온도 45.0°C", DemoThermal.stopDetail(hotBattery))
    }

    @Test fun gpuChipNamesThePhoneAcceleratorInEitherState() {
        assertEquals("폰 GPU 가속 켜짐", DemoFormat.chip(DemoFormat.PHONE_GPU, true))
        assertEquals("폰 GPU 가속 꺼짐", DemoFormat.chip(DemoFormat.PHONE_GPU, false))
    }

    @Test fun progressLineYieldsFramesTemperatureAndBattery() {
        val p = DemoStatus.parse("flight flight 처리 3450 · 큐 22 · 온도 32.0 · 배터리 74%") as DemoStatus.Progress
        assertEquals("flight", p.phase)
        assertEquals(3450L, p.processed)
        assertEquals(32.0, p.tempC!!, 1e-9)
        assertEquals(74, p.batteryPct)
        val warm = DemoStatus.parse("measure warmup 처리 10 · 큐 0 · 온도 null · 배터리 null%") as DemoStatus.Progress
        assertEquals("warmup", warm.phase)
        assertEquals(10L, warm.processed)
        assertNull(warm.tempC)
        assertNull(warm.batteryPct)
    }

    @Test fun endLineYieldsReasonFramesAndSession() {
        val e = DemoStatus.parse("끝: user_stop · 처리 4102 · 세션 20261129-093041-a3b915c2") as DemoStatus.Ended
        assertEquals("user_stop", e.reason)
        assertEquals(4102L, e.processed)
        assertEquals("20261129-093041-a3b915c2", e.session)
    }

    @Test fun otherTextIsKeptAsANoteNotGuessed() {
        assertEquals(DemoStatus.Note("idle 기준 5.0s"), DemoStatus.parse("idle 기준 5.0s"))
        assertEquals(DemoStatus.Note("flight flight 처리 많음"), DemoStatus.parse("flight flight 처리 많음"))
        assertEquals(DemoStatus.Note("끝: user_stop"), DemoStatus.parse("끝: user_stop"))
        assertEquals(DemoStatus.Note(""), DemoStatus.parse(""))
    }

    @Test fun elapsedAndCountsAreFormattedForReading() {
        assertEquals("00:00", DemoFormat.elapsed(0))
        assertEquals("00:00", DemoFormat.elapsed(-5))
        assertEquals("00:42", DemoFormat.elapsed(42_900))
        assertEquals("12:05", DemoFormat.elapsed(725_000))
        assertEquals("1:02:03", DemoFormat.elapsed(3_723_000))
        assertEquals("0", DemoFormat.count(0))
        assertEquals("999", DemoFormat.count(999))
        assertEquals("3,450", DemoFormat.count(3450))
        assertEquals("1,234,567", DemoFormat.count(1_234_567))
        assertEquals("32.0°", DemoFormat.temp(32.0))
        assertEquals("–", DemoFormat.temp(null))
        assertEquals("74%", DemoFormat.battery(74))
        assertEquals("–", DemoFormat.battery(null))
        assertEquals("28", DemoFormat.fps(27.9))
        assertEquals("–", DemoFormat.fps(null))
        assertEquals("87%", DemoFormat.score(0.866))
        assertEquals("100%", DemoFormat.score(1.7))
        assertEquals("0%", DemoFormat.score(-0.2))
        assertEquals("13.2", DemoFormat.inferenceMs(13.246))
        assertEquals("–", DemoFormat.inferenceMs(null))
        assertEquals("지금 화면 3개\n검출된 프레임 12 / 처리 30", DemoFormat.frameSummary(3, 12, 30))
        assertEquals("지금 화면 –\n검출된 프레임 0 / 처리 0", DemoFormat.frameSummary(null, 0, 0))
    }

    @Test fun endReasonsReadAsPlainWords() {
        assertEquals("정지", DemoFormat.endReason("user_stop"))
        assertEquals("완료", DemoFormat.endReason("completed"))
        assertEquals("보호 정지", DemoFormat.endReason("safety_stop"))
        assertEquals("한도 도달", DemoFormat.endReason("budget_stop"))
        assertEquals("other_reason", DemoFormat.endReason("other_reason"))
    }

    @Test fun displayThresholdUsesInclusiveUnroundedModelScore() {
        val threshold = DemoDisplayThreshold.SEVENTY
        assertFalse(threshold.includes(0.69))
        assertFalse(threshold.includes(0.699))
        assertTrue(threshold.includes(0.70))
        assertTrue(threshold.includes(0.70f.toDouble()))
        assertTrue(DemoDisplayThreshold.FIFTY.includes(0.69))
        assertFalse(DemoDisplayThreshold.FIFTY.includes(0.49))
        assertFalse(DemoDisplayThreshold.TWENTY_FIVE.includes(0.249))
        assertTrue(DemoDisplayThreshold.TWENTY_FIVE.includes(0.25))
    }

    @Test fun thresholdSelectionRestoresFromStoredValue() {
        var storedPercent = -1
        fun settings() = DemoDisplaySettings({ storedPercent }, { storedPercent = it })
        val buildDefault = System.getProperty("nova508DemoDefaultThreshold", "70").toInt()
        assertEquals(buildDefault, DemoDisplayThreshold.DEFAULT.percent)
        assertEquals(buildDefault, settings().threshold.percent)
        assertEquals(-1, storedPercent)
        assertEquals((listOf(25, 50, 70) + buildDefault).distinct().sorted(), DemoDisplayThreshold.options.map { it.percent })
        for (threshold in DemoDisplayThreshold.options) {
            settings().threshold = threshold
            assertEquals(threshold.percent, storedPercent)
            assertEquals(threshold, settings().threshold)
        }
    }

    @Test fun sessionInputRecordsThresholdAtStartAndEnd() {
        var stored = 50
        val settings = DemoDisplaySettings({ stored }, { stored = it })
        val source = settings.recordThreshold(object : FrameSource {
            override val captureSource = "file_replay"
            override fun next(timeoutMs: Long) = null
            override fun info() = JSONObject().put("kind", "validation_video")
            override fun close() {}
        })
        val headerInput = source.info()
        settings.threshold = DemoDisplayThreshold.TWENTY_FIVE
        val finalInput = source.info()
        assertEquals(50, headerInput.getInt("display_threshold_percent"))
        assertEquals(25, finalInput.getInt("display_threshold_percent"))
        assertEquals("validation_video", finalInput.getString("kind"))
    }

    @Test fun fpsNeedsTwoReadingsAndIgnoresStalledOrBackwardCounts() {
        val m = FpsMeter()
        assertNull(m.update(10, 1_000))
        assertEquals(20.0, m.update(30, 2_000)!!, 1e-9)
        // 수가 늘지 않았거나 시간이 흐르지 않은 읽기는 버리고 앞 값을 유지한다.
        assertEquals(20.0, m.update(30, 2_500)!!, 1e-9)
        assertEquals(20.0, m.update(40, 2_000)!!, 1e-9)
        // 새 읽기는 앞 값과 섞는다(튀는 값 완화): 0.7 × 20 + 0.3 × 40.
        assertEquals(26.0, m.update(70, 3_000)!!, 1e-9)
        // 수가 줄면 새 세션으로 보고 처음부터 다시 잰다.
        assertNull(m.update(5, 3_500))
        m.reset()
        assertNull(m.update(100, 9_000))
    }

    @Test fun frameFitsInsideTheViewWithoutCropping() {
        val tall = Fit.of(1080, 1440, 1080, 1479)!!
        assertEquals(1.0f, tall.scale, 1e-6f)
        assertEquals(0f, tall.left, 1e-6f)
        assertEquals(19.5f, tall.top, 1e-6f)
        assertEquals(1080f, tall.width, 1e-6f)
        assertEquals(1440f, tall.height, 1e-6f)
        val wide = Fit.of(1440, 1080, 1080, 1479)!!
        assertEquals(0.75f, wide.scale, 1e-6f)
        assertEquals(0f, wide.left, 1e-6f)
        assertEquals((1479 - 810) / 2f, wide.top, 1e-6f)
        val narrow = Fit.of(1080, 1440, 2000, 720)!!
        assertEquals(0.5f, narrow.scale, 1e-6f)
        assertEquals((2000 - 540) / 2f, narrow.left, 1e-6f)
        assertEquals(0f, narrow.top, 1e-6f)
        assertNull(Fit.of(0, 1440, 1080, 1479))
        assertNull(Fit.of(1080, 1440, 1080, 0))
    }

    @Test fun boxFollowsTheFrameAndStaysInsideIt() {
        val fit = Fit.of(1440, 1080, 1080, 1479)!!
        val box = fit.box(Detection(0, 0, 0.9, 144.0, 108.0, 720.0, 540.0))
        assertEquals(108f, box.left, 1e-4f)
        assertEquals(fit.top + 81f, box.top, 1e-4f)
        assertEquals(648f, box.right, 1e-4f)
        assertEquals(fit.top + 486f, box.bottom, 1e-4f)
        // 프레임 밖으로 나간 상자는 프레임 가장자리에서 자른다.
        val out = fit.box(Detection(0, 0, 0.9, -50.0, -50.0, 5000.0, 5000.0))
        assertEquals(fit.left, out.left, 1e-4f)
        assertEquals(fit.top, out.top, 1e-4f)
        assertEquals(fit.left + fit.width, out.right, 1e-4f)
        assertEquals(fit.top + fit.height, out.bottom, 1e-4f)
    }

    @Test fun eventRowsSayWhatWasFound() {
        val id = "0f8fad5b-d9cb-469f-a165-70867728950e"
        assertEquals("검출 2", DemoEventLabel.title(DemoEventChoice(id, 2, held = false)))
        assertEquals("검출 2, 보류", DemoEventLabel.title(DemoEventChoice(id, 2, held = true)))
        assertEquals("보류", DemoEventLabel.title(DemoEventChoice(id, 0, held = true)))
        // 검출이 없다는 사실만 적는다. 결함이 없다고 말하지 않는다.
        assertEquals("검출 없음", DemoEventLabel.title(DemoEventChoice(id, 0, held = false)))
        assertEquals("본문 변경으로 격리", DemoEventLabel.title(DemoEventChoice(id, 0, false, integrityIssue = true)))
        assertEquals("0f8fad5b", DemoEventLabel.detail(DemoEventChoice(id, 1, false)))
        assertEquals("직접 촬영 사건 18건", DemoEventLabel.heading(18, ownCapture = true))
        assertEquals("합성 사건 3건", DemoEventLabel.heading(3, ownCapture = false))
        assertEquals("보낼 사건이 없습니다", DemoEventLabel.heading(0, ownCapture = false))
    }

    @Test fun noticesKeepTheScopeStatement() {
        for (word in listOf("합성", "랜덤 초기화", "대역", "정확도 평가 아님")) assertTrue(word, DemoBundle.BADGE.contains(word))
        for (word in listOf("직접 촬영", "정확도 평가 아님")) assertTrue(word, DemoFlight.BADGE.contains(word))
        // 한 줄로 그리는 자리다. 줄바꿈이 들어가면 화면에서 잘린다.
        assertFalse(DemoBundle.BADGE.contains("\n"))
        assertFalse(DemoFlight.BADGE.contains("\n"))
    }

    @Test fun e01KeepsScratchColorAndSingleTotal() {
        val e01 = DemoDetectionTypes(ClassMaps.E01_SCRATCH_NC1_V1)
        assertEquals("긁힘", e01.style(0).label)
        assertEquals(DemoPalette.ACCENT, e01.style(0).color)
        assertEquals("검출", e01.style(1).label)
        assertNull(e01.summary(emptyList()))
        assertEquals("검출", DemoDetectionTypes(ClassMaps.SYNTH_CMAP_0).style(0).label)
        assertEquals("검출", DemoDetectionTypes().style(0).label)
    }

    @Test fun e02NamesBothClassesAndCountsTheCurrentFilteredFrame() {
        val e02 = DemoDetectionTypes(ClassMaps.E02_SCRATCH_FLAKING_NC2_V1)
        assertEquals("긁힘", e02.style(0).label)
        assertEquals("도막떨어짐", e02.style(1).label)
        assertNotEquals(e02.style(0).color, e02.style(1).color)
        val scratch = Detection(0, 0, 0.70, 1.0, 2.0, 3.0, 4.0)
        val flaking = scratch.copy(classIndex = 1)
        val hidden = scratch.copy(classIndex = 1, score = 0.69)
        val visible = (List(61) { flaking } + scratch + hidden).filter { DemoDisplayThreshold.SEVENTY.includes(it.score) }
        assertEquals("긁힘 1개 · 도막떨어짐 61개", e02.summary(visible))
        assertEquals("긁힘 0개 · 도막떨어짐 0개", e02.summary(emptyList()))
    }

    @Test fun labelsGoToTheHighestScoresOnly() {
        assertEquals(emptyList<Int>(), BoxLabels.pick(emptyList()))
        // 적으면 모두 붙인다(점수 높은 순).
        assertEquals(listOf(1, 2, 0), BoxLabels.pick(listOf(0.3, 0.9, 0.5)))
        // 점수가 같으면 앞선 것부터, 정한 수까지만.
        assertEquals((0 until BoxLabels.MAX).toList(), BoxLabels.pick(List(100) { 0.53 }))
        assertEquals(listOf(7, 0), BoxLabels.pick(List(8) { if (it == 7) 0.9 else 0.4 }, max = 2))
        assertEquals(emptyList<Int>(), BoxLabels.pick(listOf(0.5), max = -1))
    }

    @Test fun labelsMoveInsideAndAvoidStatusAndEarlierLabels() {
        val frame = Fit.Box(0f, 0f, 200f, 200f)
        val box = Fit.Box(20f, 4f, 100f, 125f)
        val status = Fit.Box(16f, 16f, 110f, 44f)
        val high = BoxLabels.place(box, frame, 80f, 24f, 2f, listOf(status))!!
        assertEquals(Fit.Box(20f, 46f, 100f, 70f), high)
        val next = BoxLabels.place(box, frame, 80f, 24f, 2f, listOf(status, high))!!
        assertEquals(Fit.Box(20f, 72f, 100f, 96f), next)
        assertNull(BoxLabels.place(box.copy(bottom = 90f), frame, 80f, 24f, 2f, listOf(status, high)))
    }
}
