package com.tacta.scorer

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** One group of dots that sit on the same surrounding colour. [name] is only a readable label. */
class ColorGroup(val name: String, val argb: Int, val count: Int)

class ScoreResult(
    /** Groups of like-coloured dots, largest first. The colours are discovered, not predefined. */
    val groups: List<ColorGroup>,
    /** Solid white dots that were ignored (surrounded by black, or no usable surrounding colour). */
    val excluded: Int,
    /** The photo with every dot ringed. */
    val annotated: Bitmap,
) {
    val total: Int get() = groups.sumOf { it.count }
}

fun Bitmap.limitedTo(maxDim: Int): Bitmap {
    val longest = max(width, height)
    if (longest <= maxDim) return this
    val s = maxDim.toFloat() / longest
    return Bitmap.createScaledBitmap(this, (width * s).toInt(), (height * s).toInt(), true)
}

/**
 * Finds pure-white dots, ignores the ones sitting on black, and groups the rest by the colour
 * around them.
 *
 * Pipeline:
 *  1. Threshold "white" in HSV (low saturation, high value) and clean up specks.
 *  2. Keep blobs that are round AND solid: a dot with anything inside it (a hole in the white
 *     mask, or colour showing through its middle, as in the digits 4 and 8 on a number badge)
 *     is not a pure white dot.
 *  3. Sample a ring around each dot (ignoring neighbouring white). If most of it is black the dot
 *     is ignored. Otherwise record the ring's median colour in CIELAB.
 *  4. Cluster those colours: the colours are discovered, not predefined. Each cluster is one score.
 */
class DotCounter(private val maxDim: Int = 2000) {

    private class Surround(val lab: DoubleArray, val rgb: IntArray)

    /**
     * [coreSatMax] / [coreSatMedian] are the saturation inside the dot's core; [surround] is null
     * when the dot is ignored (black or no usable colour around it).
     */
    private class Dot(
        val cx: Float,
        val cy: Float,
        val r: Float,
        val area: Double,
        val coreSatMax: Int,
        val coreSatMedian: Int,
        val surround: Surround?,
    )

    private class Cluster(var l: Double, var a: Double, var b: Double, var n: Int, val members: MutableList<Dot>)

    /**
     * @param whiteMinV minimum HSV brightness (0..255) for a pixel to count as white.
     * @param groupTolerance how different two colours may be (CIELAB distance) and still be one group.
     */
    fun analyze(source: Bitmap, whiteMinV: Int = 175, groupTolerance: Double = 22.0): ScoreResult {
        var bmp = source.limitedTo(maxDim)
        if (bmp.config != Bitmap.Config.ARGB_8888) bmp = bmp.copy(Bitmap.Config.ARGB_8888, false)

        val mats = ArrayList<Mat>()
        fun <T : Mat> track(m: T): T { mats.add(m); return m }
        val contours = ArrayList<MatOfPoint>()

        try {
            val rgba = track(Mat())
            Utils.bitmapToMat(bmp, rgba)
            val rgb = track(Mat())
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
            Imgproc.GaussianBlur(rgb, rgb, Size(3.0, 3.0), 0.0)
            val hsv = track(Mat())
            Imgproc.cvtColor(rgb, hsv, Imgproc.COLOR_RGB2HSV)
            val lab = track(Mat())
            Imgproc.cvtColor(rgb, lab, Imgproc.COLOR_RGB2Lab)

            val white = track(Mat())
            Core.inRange(
                hsv,
                Scalar(0.0, 0.0, whiteMinV.toDouble()),
                Scalar(179.0, WHITE_MAX_SAT.toDouble(), 255.0),
                white,
            )
            val kernel = track(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0)))
            Imgproc.morphologyEx(white, white, Imgproc.MORPH_OPEN, kernel)

            // RETR_CCOMP gives outer boundaries plus the boundaries of any holes inside them.
            // A hole means something is inside the white blob, so it is not a pure white dot.
            // (It also keeps dots that sit inside a big white table region, unlike RETR_EXTERNAL.)
            val hierarchy = track(Mat())
            Imgproc.findContours(white, contours, hierarchy, Imgproc.RETR_CCOMP, Imgproc.CHAIN_APPROX_SIMPLE)

            val imageArea = bmp.width.toDouble() * bmp.height
            val dots = ArrayList<Dot>()

            for (i in contours.indices) {
                val node = hierarchy.get(0, i)           // [next, previous, firstChild, parent]
                if (node[3] >= 0) continue               // this contour is a hole, not a blob

                val c = contours[i]
                val area = Imgproc.contourArea(c)
                if (area < MIN_AREA || area > imageArea * MAX_AREA_FRACTION) continue

                var holeArea = 0.0
                var child = node[2].toInt()
                while (child >= 0) {
                    holeArea += Imgproc.contourArea(contours[child])
                    child = hierarchy.get(0, child)[0].toInt()
                }
                if (holeArea > area * MAX_HOLE_FRACTION) continue // something inside: not pure white

                val c2f = MatOfPoint2f(*c.toArray())
                val perimeter = Imgproc.arcLength(c2f, true)
                c2f.release()
                if (perimeter <= 0.0) continue

                val circularity = 4.0 * PI * area / (perimeter * perimeter)
                val box = Imgproc.boundingRect(c)
                val aspect = box.width.toDouble() / box.height
                if (circularity < MIN_CIRCULARITY || aspect < 0.6 || aspect > 1.6) continue

                val m = Imgproc.moments(c)
                val cx = (m.m10 / m.m00).toFloat()
                val cy = (m.m01 / m.m00).toFloat()
                val r = sqrt(area / PI).toFloat()

                val core = coreSaturation(hsv, cx, cy, r)
                dots.add(Dot(cx, cy, r, area, core[0], core[1], sampleSurround(hsv, lab, rgb, cx, cy, r)))
            }

            // A pure white dot has nothing inside it. On a blurry or low-resolution photo the
            // small holes in digits such as 4 and 8 blur into a pale tint that still passes the
            // white threshold, so check the interior directly: its saturation must stay close to
            // the photo's own white level (measured, so a warm or cool tint doesn't matter).
            val pure = if (dots.isEmpty()) dots else {
                val whiteLevel = dots.map { it.coreSatMedian }.sorted()[dots.size / 2]
                val limit = max(MIN_CORE_SAT_LIMIT, whiteLevel + CORE_SAT_MARGIN)
                dots.filter { it.coreSatMax <= limit }
            }

            // Reject blobs far from the typical dot size (small highlights, big white patches).
            val kept = if (pure.isEmpty()) pure else {
                val median = pure.map { it.area }.sorted()[pure.size / 2]
                pure.filter { it.area in median * MIN_SIZE_RATIO..median * MAX_SIZE_RATIO }
            }

            val counted = kept.filter { it.surround != null }
            val excluded = kept.filter { it.surround == null }

            val clusters = cluster(counted, groupTolerance)
            val groups = nameGroups(clusters)
            val colorOf = HashMap<Dot, Int>()
            clusters.forEachIndexed { i, cl -> cl.members.forEach { colorOf[it] = groups[i].argb } }

            return ScoreResult(
                groups = groups.sortedByDescending { it.count },
                excluded = excluded.size,
                annotated = annotate(bmp, counted, excluded, colorOf),
            )
        } finally {
            mats.forEach { it.release() }
            contours.forEach { it.release() }
        }
    }

    /**
     * Looks at the ring around a dot. Returns null when the dot should be ignored: it is on a
     * photo edge, has no non-white surroundings, or is mostly surrounded by black.
     */
    private fun sampleSurround(hsv: Mat, lab: Mat, rgb: Mat, cx: Float, cy: Float, r: Float): Surround? {
        val inner = r * RING_INNER
        val outer = r * RING_OUTER
        val x0 = max(0, floor(cx - outer).toInt())
        val y0 = max(0, floor(cy - outer).toInt())
        val x1 = min(hsv.cols(), ceil(cx + outer).toInt() + 1)
        val y1 = min(hsv.rows(), ceil(cy + outer).toInt() + 1)
        val w = x1 - x0
        val h = y1 - y0
        if (w <= 0 || h <= 0) return null

        val rect = Rect(x0, y0, w, h)
        val hb = bytesOf(hsv, rect)
        val lb = bytesOf(lab, rect)
        val rb = bytesOf(rgb, rect)

        val capacity = w * h
        val ls = IntArray(capacity); val aas = IntArray(capacity); val bs = IntArray(capacity)
        val rs = IntArray(capacity); val gs = IntArray(capacity); val bls = IntArray(capacity)
        var usable = 0
        var ringPixels = 0
        var whitePixels = 0
        var blackPixels = 0

        val inner2 = inner * inner
        val outer2 = outer * outer
        for (y in 0 until h) {
            val dy = (y + y0) - cy
            for (x in 0 until w) {
                val dx = (x + x0) - cx
                val d2 = dx * dx + dy * dy
                if (d2 < inner2 || d2 > outer2) continue
                ringPixels++
                val i = (y * w + x) * 3
                val sat = hb[i + 1].toInt() and 0xFF
                val value = hb[i + 2].toInt() and 0xFF
                // Lab chroma = how colourful the pixel is (a and b are stored with a +128 offset)
                val da = (lb[i + 1].toInt() and 0xFF) - 128
                val db = (lb[i + 2].toInt() and 0xFF) - 128
                val chroma2 = da * da + db * db
                when {
                    sat <= WHITE_MAX_SAT && value >= NEIGHBOR_WHITE_MIN_V -> whitePixels++
                    // Black = very dark, OR dark with little colour. A camera often renders black
                    // cards as grey-green or teal-tinted; the scorable colours are far more vivid.
                    value < BLACK_MAX_V ||
                        (value < BLACK_SOFT_MAX_V && chroma2 < BLACK_MAX_CHROMA * BLACK_MAX_CHROMA) -> blackPixels++
                    else -> {
                        ls[usable] = lb[i].toInt() and 0xFF
                        aas[usable] = lb[i + 1].toInt() and 0xFF
                        bs[usable] = lb[i + 2].toInt() and 0xFF
                        rs[usable] = rb[i].toInt() and 0xFF
                        gs[usable] = rb[i + 1].toInt() and 0xFF
                        bls[usable] = rb[i + 2].toInt() and 0xFF
                        usable++
                    }
                }
            }
        }
        if (ringPixels == 0) return null

        val expected = PI * (outer2 - inner2)
        if (ringPixels / expected < MIN_RING_COVERAGE) return null
        val nonWhite = ringPixels - whitePixels
        if (nonWhite.toFloat() / ringPixels < MIN_NON_WHITE_FRACTION) return null
        if (blackPixels.toFloat() / nonWhite >= MAX_BLACK_FRACTION) return null
        if (usable < MIN_USABLE_PIXELS) return null

        // OpenCV 8-bit Lab: L = L*255/100, a and b are offset by 128.
        val lStar = median(ls, usable) * 100.0 / 255.0
        val aStar = median(aas, usable) - 128.0
        val bStar = median(bs, usable) - 128.0
        return Surround(
            lab = doubleArrayOf(lStar, aStar, bStar),
            rgb = intArrayOf(median(rs, usable), median(gs, usable), median(bls, usable)),
        )
    }

    /** Returns [max, median] saturation inside the dot's core (inner 60% of its radius). */
    private fun coreSaturation(hsv: Mat, cx: Float, cy: Float, r: Float): IntArray {
        val reach = ceil(r).toInt() + 2
        val x0 = max(0, floor(cx).toInt() - reach)
        val y0 = max(0, floor(cy).toInt() - reach)
        val x1 = min(hsv.cols(), floor(cx).toInt() + reach + 1)
        val y1 = min(hsv.rows(), floor(cy).toInt() + reach + 1)
        val w = x1 - x0
        val h = y1 - y0
        if (w <= 0 || h <= 0) return intArrayOf(0, 0)

        val buf = bytesOf(hsv, Rect(x0, y0, w, h))
        val radius = max(r * CORE_FRACTION, 1f)
        val radius2 = radius * radius
        val sats = IntArray(w * h)
        var n = 0
        for (y in 0 until h) {
            val dy = (y + y0) - cy
            for (x in 0 until w) {
                val dx = (x + x0) - cx
                if (dx * dx + dy * dy <= radius2) sats[n++] = buf[(y * w + x) * 3 + 1].toInt() and 0xFF
            }
        }
        if (n == 0) return intArrayOf(0, 0)
        val sorted = sats.copyOf(n)
        sorted.sort()
        return intArrayOf(sorted[n - 1], sorted[n / 2])
    }

    private fun bytesOf(m: Mat, rect: Rect): ByteArray {
        val view = m.submat(rect)
        val copy = Mat()
        view.copyTo(copy) // contiguous copy so get() returns w*h*3 bytes
        view.release()
        val buf = ByteArray(rect.width * rect.height * 3)
        copy.get(0, 0, buf)
        copy.release()
        return buf
    }

    private fun median(values: IntArray, n: Int): Int {
        val c = values.copyOf(n)
        c.sort()
        return c[n / 2]
    }

    // ---- Grouping by colour --------------------------------------------------------------

    /** Colour distance. Lightness counts for less than chroma so lighting changes don't split groups. */
    private fun distance(a: Cluster, b: Cluster): Double {
        val dl = (a.l - b.l) * LIGHTNESS_WEIGHT
        val da = a.a - b.a
        val db = a.b - b.b
        return sqrt(dl * dl + da * da + db * db)
    }

    private fun cluster(dots: List<Dot>, tolerance: Double): List<Cluster> {
        // Pass 1: cheaply collapse near-identical colours so pass 2 stays small.
        val clusters = ArrayList<Cluster>()
        for (d in dots) {
            val s = d.surround!!.lab
            val probe = Cluster(s[0], s[1], s[2], 1, mutableListOf(d))
            val nearest = clusters.minByOrNull { distance(it, probe) }
            if (nearest != null && distance(nearest, probe) < tolerance * 0.4) merge(nearest, probe)
            else clusters.add(probe)
        }
        // Pass 2: repeatedly merge the two closest groups until none are within the tolerance.
        while (clusters.size > 1) {
            var bi = -1; var bj = -1; var best = Double.MAX_VALUE
            for (i in clusters.indices) for (j in i + 1 until clusters.size) {
                val dist = distance(clusters[i], clusters[j])
                if (dist < best) { best = dist; bi = i; bj = j }
            }
            if (best >= tolerance) break
            merge(clusters[bi], clusters[bj])
            clusters.removeAt(bj)
        }
        return clusters
    }

    private fun merge(into: Cluster, other: Cluster) {
        val total = (into.n + other.n).toDouble()
        into.l = (into.l * into.n + other.l * other.n) / total
        into.a = (into.a * into.n + other.a * other.n) / total
        into.b = (into.b * into.n + other.b * other.n) / total
        into.n += other.n
        into.members.addAll(other.members)
    }

    /** Swatch colour = average of the members' surrounding colours. Name is only a readable label. */
    private fun nameGroups(clusters: List<Cluster>): List<ColorGroup> {
        val swatches = clusters.map { cl ->
            val n = cl.members.size
            Color.rgb(
                cl.members.sumOf { it.surround!!.rgb[0] } / n,
                cl.members.sumOf { it.surround!!.rgb[1] } / n,
                cl.members.sumOf { it.surround!!.rgb[2] } / n,
            )
        }
        val base = swatches.map { describe(it) }
        val seen = HashMap<String, Int>()
        return clusters.mapIndexed { i, cl ->
            val dupes = base.count { it == base[i] }
            val label = if (dupes > 1) "${base[i]} ${seen.merge(base[i], 1, Int::plus)}" else base[i]
            ColorGroup(label, swatches[i], cl.members.size)
        }
    }

    private fun describe(argb: Int): String {
        val hsv = FloatArray(3)
        Color.colorToHSV(argb, hsv)
        val (h, s, v) = hsv
        return when {
            s < 0.15f -> if (v > 0.8f) "White" else "Gray"
            h < 15f || h >= 345f -> if (s < 0.5f && v > 0.8f) "Pink" else "Red"
            h < 45f -> if (v < 0.6f) "Brown" else "Orange"
            h < 70f -> "Yellow"
            h < 165f -> "Green"
            h < 200f -> "Teal"
            h < 260f -> "Blue"
            h < 300f -> "Purple"
            else -> "Pink"
        }
    }

    // ---- Drawing -----------------------------------------------------------------------------

    /**
     * Counted dots: black halo + ring in their group's colour (a ring that clashes with the card
     * it sits on means the dot was grouped wrongly). Ignored dots: thin grey ring.
     */
    private fun annotate(bmp: Bitmap, counted: List<Dot>, excluded: List<Dot>, colorOf: Map<Dot, Int>): Bitmap {
        val out = bmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val stroke = max(2f, max(bmp.width, bmp.height) / 700f)
        val halo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = stroke * 3f
            color = Color.BLACK
        }
        val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = stroke
        }
        for (d in counted) {
            val radius = d.r * 1.7f + stroke
            ring.color = colorOf[d] ?: Color.WHITE
            canvas.drawCircle(d.cx, d.cy, radius, halo)
            canvas.drawCircle(d.cx, d.cy, radius, ring)
        }
        ring.color = 0xFF9E9E9E.toInt()
        ring.strokeWidth = max(1f, stroke / 2f)
        for (d in excluded) canvas.drawCircle(d.cx, d.cy, d.r * 1.5f + stroke, ring)
        return out
    }

    private companion object {
        const val WHITE_MAX_SAT = 60          // white = low saturation...
        const val MIN_AREA = 15.0             // px^2 at analysis resolution
        const val MAX_AREA_FRACTION = 0.01
        const val MIN_CIRCULARITY = 0.75      // real dots measured >= 0.84 in tests; digit fragments 0.69-0.73
        const val MAX_HOLE_FRACTION = 0.04    // a pure white dot has (almost) no holes in its mask
        const val CORE_FRACTION = 0.6f        // "core" = inner 60% of the dot's radius
        const val MIN_CORE_SAT_LIMIT = 38     // real dots measured <= 30 inside; blurred digit holes >= 47
        const val CORE_SAT_MARGIN = 20        // allowed rise above the photo's own white level
        const val RING_INNER = 1.4f           // ring radii as multiples of the dot radius
        const val RING_OUTER = 2.3f
        const val NEIGHBOR_WHITE_MIN_V = 150  // ring pixels this white are neighbouring dots / white face
        const val BLACK_MAX_V = 70            // ring pixels darker than this are always "black"
        const val BLACK_SOFT_MAX_V = 130      // ...and so are pixels darker than this with little colour:
        const val BLACK_MAX_CHROMA = 30       //    Lab chroma below this (tinted blacks read 0-24, scorable colours 40+)
        const val MAX_BLACK_FRACTION = 0.5f   // ignore the dot if this much of its surroundings is black
        const val MIN_NON_WHITE_FRACTION = 0.40f
        const val MIN_USABLE_PIXELS = 8
        const val MIN_RING_COVERAGE = 0.75f
        const val MIN_SIZE_RATIO = 0.35
        const val MAX_SIZE_RATIO = 2.8
        const val LIGHTNESS_WEIGHT = 0.35
    }
}
