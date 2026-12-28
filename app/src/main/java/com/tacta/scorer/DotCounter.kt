package com.tacta.scorer

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlin.math.max

/** One card colour and the number of dots counted on it. */
class ColorGroup(val name: String, val argb: Int, val count: Int)

class ScoreResult(
    /** Colours with at least one dot, highest score first. */
    val groups: List<ColorGroup>,
    /** The photo with every counted dot ringed. */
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

/** Android side of the scorer: converts the bitmap, runs [DotDetector] and draws the result. */
class DotCounter(private val maxDim: Int) {

    private val detector = DotDetector()

    /** @param sensitivity 0..100, see [DotDetector.detect]. */
    fun analyze(source: Bitmap, sensitivity: Int = 50): ScoreResult {
        var bmp = source.limitedTo(maxDim)
        if (bmp.config != Bitmap.Config.ARGB_8888) bmp = bmp.copy(Bitmap.Config.ARGB_8888, false)

        val rgba = Mat()
        val rgb = Mat()
        val dots = try {
            Utils.bitmapToMat(bmp, rgba)
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
            detector.detect(rgb, sensitivity)
        } finally {
            rgba.release()
            rgb.release()
        }

        val groups = dots.groupBy { it.color }
            .map { (color, members) -> ColorGroup(color.label, color.argb, members.size) }
            .sortedByDescending { it.count }
        return ScoreResult(groups, annotate(bmp, dots))
    }

    /** Black halo + ring in the colour the dot was counted for, so mistakes are easy to spot. */
    private fun annotate(bmp: Bitmap, dots: List<Dot>): Bitmap {
        val out = bmp.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val stroke = max(2f, max(bmp.width, bmp.height) / 600f)
        val halo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = stroke * 2.5f
            color = Color.BLACK
        }
        val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = stroke
        }
        for (d in dots) {
            val radius = d.r * 1.7f + stroke
            ring.color = d.color.argb
            canvas.drawCircle(d.x, d.y, radius, halo)
            canvas.drawCircle(d.x, d.y, radius, ring)
        }
        return out
    }
}
