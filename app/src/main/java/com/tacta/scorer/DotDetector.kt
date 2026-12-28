package com.tacta.scorer

import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cbrt
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The six TACTA card colours. [hue] is the CIELAB hue angle (degrees) measured from a photo of
 * the real cards, after white balancing. [argb] is only used for drawing.
 */
enum class CardColor(val label: String, val hue: Double, val argb: Int) {
    ORANGE("Orange", 69.0, 0xFFFF9800.toInt()),
    GREEN("Green", 122.0, 0xFF4CD137.toInt()),
    BLUE("Blue", -100.0, 0xFF29B6F6.toInt()),
    PURPLE("Purple", -44.0, 0xFFB36BFF.toInt()),
    PINK("Pink", 9.0, 0xFFFF4FA3.toInt()),
    RED("Red", 33.0, 0xFFFF2D2D.toInt()),
}

/** A scoring dot, in the coordinates of the image passed to [DotDetector.detect]. */
class Dot(val x: Float, val y: Float, val r: Float, val color: CardColor)

/**
 * A scoring dot is a small, filled, pale ellipse whose surroundings are almost entirely one of
 * the six card colours. Black card faces, the table, the printed lines and the centre badges all
 * fail that test, so there is no separate "ignore black" step.
 *
 * Plain OpenCV with no Android classes, so it can be tested on a desktop JVM.
 */
class DotDetector {

    private class Candidate(
        val x: Double,
        val y: Double,
        val r: Double,
        val color: CardColor,
        val score: Double,
    )

    /** Pixels of the working image, copied out once: reading a Mat pixel by pixel is very slow. */
    private class Pixels(val data: ByteArray, val w: Int, val h: Int) {
        fun channel(x: Int, y: Int, c: Int): Int = data[(y * w + x) * 3 + c].toInt() and 0xFF
    }

    /**
     * @param rgbIn 8-bit, 3-channel RGB image.
     * @param sensitivity 0..100. Higher accepts dimmer dots and less uniform surroundings.
     */
    fun detect(rgbIn: Mat, sensitivity: Int = 50): List<Dot> {
        // Small photos (emulator cameras, screenshots) are enlarged so a dot covers enough pixels.
        val longest = max(rgbIn.cols(), rgbIn.rows())
        val scale = if (longest < MIN_WORKING_SIZE) MIN_WORKING_SIZE.toDouble() / longest else 1.0

        val rgb = Mat()
        val whiteness = Mat()
        val mask = Mat()
        val channels = ArrayList<Mat>()
        try {
            if (scale > 1.0) Imgproc.resize(rgbIn, rgb, Size(), scale, scale, Imgproc.INTER_CUBIC)
            else rgbIn.copyTo(rgb)

            val data = ByteArray(rgb.cols() * rgb.rows() * 3)
            rgb.get(0, 0, data)
            val pixels = Pixels(data, rgb.cols(), rgb.rows())

            // min(R, G, B) is high only for pale pixels: coloured card ink always has one low channel.
            Core.split(rgb, channels)
            Core.min(channels[0], channels[1], whiteness)
            Core.min(whiteness, channels[2], whiteness)

            val minBrightness = 180 - sensitivity
            val minRingAgreement = 0.86 - sensitivity * 0.0022
            val maxArea = (max(rgb.cols(), rgb.rows()) / 30.0).pow(2)

            // No single threshold suits every lighting condition, so try a range of them and keep
            // each dot's best-looking version.
            val candidates = ArrayList<Candidate>()
            for (level in FIRST_LEVEL..LAST_LEVEL step LEVEL_STEP) {
                Imgproc.threshold(whiteness, mask, level.toDouble(), 255.0, Imgproc.THRESH_BINARY)
                findBlobs(mask, maxArea, pixels, minBrightness, minRingAgreement, candidates)
            }

            return consistentSize(removeDuplicates(candidates)).map {
                Dot((it.x / scale).toFloat(), (it.y / scale).toFloat(), (it.r / scale).toFloat(), it.color)
            }
        } finally {
            rgb.release()
            whiteness.release()
            mask.release()
            channels.forEach { it.release() }
        }
    }

    private fun findBlobs(
        mask: Mat,
        maxArea: Double,
        pixels: Pixels,
        minBrightness: Int,
        minRingAgreement: Double,
        out: MutableList<Candidate>,
    ) {
        val contours = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        try {
            Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_CCOMP, Imgproc.CHAIN_APPROX_NONE)
            for (i in contours.indices) {
                val node = hierarchy.get(0, i) // [next, previous, firstChild, parent]
                if (node[3] >= 0) continue     // the boundary of a hole, not a blob
                val contour = contours[i]
                if (contour.rows() < 8) continue

                val m = Imgproc.moments(contour)
                val area = m.m00
                if (area < MIN_AREA || area > maxArea) continue

                // Fit an ellipse from the second moments: a dot seen at an angle is an ellipse.
                val xx = m.mu20 / area
                val yy = m.mu02 / area
                val xy = m.mu11 / area
                val spread = sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)
                val major = (xx + yy + spread) / 2
                val minor = (xx + yy - spread) / 2
                if (minor <= 0.0 || major / minor > MAX_ELONGATION * MAX_ELONGATION) continue
                val fill = area / (4 * PI * sqrt(major * minor)) // 1.0 for a solid ellipse
                if (fill < MIN_FILL || fill > MAX_FILL) continue
                if (area / hullArea(contour) < MIN_SOLIDITY) continue

                var holes = 0.0
                var child = node[2].toInt()
                while (child >= 0) {
                    holes += Imgproc.contourArea(contours[child])
                    child = hierarchy.get(0, child)[0].toInt()
                }
                if (holes > area * MAX_HOLE_FRACTION) continue

                val angle = 0.5 * atan2(2 * xy, xx - yy)
                val cx = m.m10 / area
                val cy = m.m01 / area
                val a = 2 * sqrt(major) + 0.5 // contours run through pixel centres, hence the +0.5
                val b = 2 * sqrt(minor) + 0.5
                examine(pixels, cx, cy, a, b, angle, minBrightness, minRingAgreement)?.let { out.add(it) }
            }
        } finally {
            hierarchy.release()
            contours.forEach { it.release() }
        }
    }

    private fun hullArea(contour: MatOfPoint): Double {
        val indices = MatOfInt()
        Imgproc.convexHull(contour, indices)
        val points = contour.toArray()
        val hull = indices.toArray().map { points[it] }
        indices.release()
        var twice = 0.0
        for (i in hull.indices) {
            val p = hull[i]
            val q = hull[(i + 1) % hull.size]
            twice += p.x * q.y - q.x * p.y
        }
        return max(abs(twice) / 2, 1.0)
    }

    /** Checks the blob is pale, then asks which card colour (if any) surrounds it. */
    private fun examine(
        px: Pixels,
        cx: Double,
        cy: Double,
        a: Double,
        b: Double,
        angle: Double,
        minBrightness: Int,
        minRingAgreement: Double,
    ): Candidate? {
        val ca = cos(angle)
        val sa = sin(angle)

        // The colour of the dot itself: its centre plus points half way out.
        val core = Array(3) { IntArray(CORE_SAMPLES) }
        for (i in 0 until CORE_SAMPLES) {
            val t = 2 * PI * i / (CORE_SAMPLES - 1)
            val k = if (i == 0) 0.0 else 0.45
            val dx = a * k * cos(t)
            val dy = b * k * sin(t)
            val x = (cx + dx * ca - dy * sa).roundToInt()
            val y = (cy + dx * sa + dy * ca).roundToInt()
            if (x < 0 || y < 0 || x >= px.w || y >= px.h) return null
            for (c in 0 until 3) core[c][i] = px.channel(x, y, c)
        }
        core.forEach { it.sort() }
        val white = IntArray(3) { core[it][CORE_SAMPLES / 2] }
        val brightest = max(white[0], max(white[1], white[2]))
        val darkest = min(white[0], min(white[1], white[2]))
        if (brightest < minBrightness) return null
        if (brightest - darkest > brightest * MAX_DOT_SATURATION) return null

        // The dot is known to be white, so any tint it has is the lighting: undo it.
        val mean = (white[0] + white[1] + white[2]) / 3.0
        val gain = DoubleArray(3) { (mean / white[it]).coerceIn(0.75, 1.35) }

        // Sample ellipses around the dot and let every sample vote for a card colour.
        val votes = IntArray(CardColor.values().size)
        var total = 0
        var ringWhiteness = 0.0
        for (k in RING_RADII) {
            for (i in 0 until RING_SAMPLES) {
                val t = 2 * PI * i / RING_SAMPLES
                // Work outwards by a fixed margin as well, so blur around tiny dots is skipped.
                val ra = max(a * k, a + 2.0)
                val rb = max(b * k, b + 2.0)
                val dx = ra * cos(t)
                val dy = rb * sin(t)
                val x = (cx + dx * ca - dy * sa).roundToInt()
                val y = (cy + dx * sa + dy * ca).roundToInt()
                total++
                if (x < 0 || y < 0 || x >= px.w || y >= px.h) continue
                val r = px.channel(x, y, 0)
                val g = px.channel(x, y, 1)
                val bl = px.channel(x, y, 2)
                ringWhiteness += min(r, min(g, bl))
                val color = classify(r * gain[0], g * gain[1], bl * gain[2])
                if (color != null) votes[color.ordinal]++
            }
        }

        val best = votes.indices.maxByOrNull { votes[it] } ?: return null
        val agreement = votes[best].toDouble() / total
        if (agreement < minRingAgreement) return null
        val contrast = darkest - ringWhiteness / total
        if (contrast < MIN_CONTRAST) return null

        // A dot is evenly white inside. A digit whose hole has blurred shut (4, 6, 9 on the centre
        // badges) still has a darker or tinted patch there.
        if (!evenlyFilled(px, cx, cy, a, b, angle, darkest - contrast * MAX_INNER_DIP)) return null

        return Candidate(cx, cy, sqrt(a * b), CardColor.values()[best], agreement + contrast / 1000.0)
    }

    /** True if nearly every pixel in the inner part of the ellipse is at least [floor] white. */
    private fun evenlyFilled(
        px: Pixels,
        cx: Double,
        cy: Double,
        a: Double,
        b: Double,
        angle: Double,
        floor: Double,
    ): Boolean {
        val ca = cos(angle)
        val sa = sin(angle)
        val ia = a * INNER_FRACTION
        val ib = b * INNER_FRACTION
        val reach = ia.toInt() + 1
        var inside = 0
        var dim = 0
        for (y in cy.roundToInt() - reach..cy.roundToInt() + reach) {
            for (x in cx.roundToInt() - reach..cx.roundToInt() + reach) {
                if (x < 0 || y < 0 || x >= px.w || y >= px.h) continue
                val u = (x - cx) * ca + (y - cy) * sa
                val v = -(x - cx) * sa + (y - cy) * ca
                if ((u / ia).pow(2) + (v / ib).pow(2) > 1.0) continue
                inside++
                if (min(px.channel(x, y, 0), min(px.channel(x, y, 1), px.channel(x, y, 2))) < floor) dim++
            }
        }
        return inside > 0 && dim <= inside * MAX_DIM_FRACTION
    }

    /** The card colour this pixel looks like, or null for black, grey, white and in-between hues. */
    private fun classify(r: Double, g: Double, b: Double): CardColor? {
        fun linear(v: Double): Double {
            val s = min(v, 255.0) / 255.0
            return if (s <= 0.04045) s / 12.92 else ((s + 0.055) / 1.055).pow(2.4)
        }
        val lr = linear(r)
        val lg = linear(g)
        val lb = linear(b)
        fun f(t: Double) = if (t > 0.008856) cbrt(t) else 7.787 * t + 16.0 / 116.0
        val fx = f((0.4124 * lr + 0.3576 * lg + 0.1805 * lb) / 0.95047)
        val fy = f(0.2126 * lr + 0.7152 * lg + 0.0722 * lb)
        val fz = f((0.0193 * lr + 0.1192 * lg + 0.9505 * lb) / 1.08883)

        val lightness = 116 * fy - 16
        val aStar = 500 * (fx - fy)
        val bStar = 200 * (fy - fz)
        if (lightness < MIN_CARD_LIGHTNESS || hypot(aStar, bStar) < MIN_CARD_CHROMA) return null

        val hue = atan2(bStar, aStar) * 180 / PI
        var nearest: CardColor? = null
        var nearestGap = MAX_HUE_GAP
        for (c in CardColor.values()) {
            var gap = abs(hue - c.hue)
            if (gap > 180) gap = 360 - gap
            if (gap < nearestGap) {
                nearestGap = gap
                nearest = c
            }
        }
        return nearest
    }

    /** The same dot is found at several thresholds: keep the best version of each. */
    private fun removeDuplicates(candidates: List<Candidate>): List<Candidate> {
        val kept = ArrayList<Candidate>()
        for (c in candidates.sortedByDescending { it.score }) {
            if (kept.none { hypot(it.x - c.x, it.y - c.y) < max(it.r, c.r) * 1.5 }) kept.add(c)
        }
        return kept
    }

    /** All dots are printed the same size, so drop anything far from the typical size. */
    private fun consistentSize(dots: List<Candidate>): List<Candidate> {
        if (dots.size < 4) return dots
        val typical = dots.map { it.r }.sorted()[dots.size / 2]
        return dots.filter { it.r in typical * 0.6..typical * 1.6 }
    }

    private companion object {
        const val MIN_WORKING_SIZE = 2000

        const val FIRST_LEVEL = 70
        const val LAST_LEVEL = 220
        const val LEVEL_STEP = 15

        const val MIN_AREA = 12.0
        const val MAX_ELONGATION = 2.0
        const val MIN_FILL = 0.96
        const val MAX_FILL = 1.08
        const val MIN_SOLIDITY = 0.91
        const val MAX_HOLE_FRACTION = 0.04

        const val CORE_SAMPLES = 9
        const val MAX_DOT_SATURATION = 0.45
        const val MIN_CONTRAST = 25.0
        const val INNER_FRACTION = 0.7
        const val MAX_INNER_DIP = 0.22
        const val MAX_DIM_FRACTION = 0.03

        val RING_RADII = doubleArrayOf(1.45, 1.75)
        const val RING_SAMPLES = 32

        const val MIN_CARD_LIGHTNESS = 22.0
        const val MIN_CARD_CHROMA = 17.0
        const val MAX_HUE_GAP = 32.0
    }
}
