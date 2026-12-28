package com.tacta.scorer

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.appcompat.widget.AppCompatImageView
import kotlin.math.min

/**
 * Shows a bitmap fitted to the screen and lets the user pinch-zoom, pan and double-tap zoom so
 * individual dots can be inspected. Swapping in a new bitmap of the same size (for example after
 * a slider change) keeps the current zoom and position.
 */
class ZoomImageView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : AppCompatImageView(context, attrs) {

    private val viewMatrix = Matrix()
    private val values = FloatArray(9)
    private val rect = RectF()
    private var bitmapWidth = 0
    private var bitmapHeight = 0
    private var fitScale = 1f
    private var userMoved = false // once true, a layout change no longer re-fits the picture

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                zoomBy(detector.scaleFactor, detector.focusX, detector.focusY)
                return true
            }
        },
    )

    private val gestures = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onDown(e: MotionEvent): Boolean = true

            override fun onScroll(e1: MotionEvent?, e2: MotionEvent, distanceX: Float, distanceY: Float): Boolean {
                viewMatrix.postTranslate(-distanceX, -distanceY)
                userMoved = true
                applyMatrix()
                return true
            }

            override fun onDoubleTap(e: MotionEvent): Boolean {
                val zoomedIn = currentScale() > fitScale * 1.5f
                val target = if (zoomedIn) fitScale else fitScale * DOUBLE_TAP_ZOOM
                zoomBy(target / currentScale(), e.x, e.y)
                return true
            }
        },
    )

    init {
        scaleType = ScaleType.MATRIX
    }

    /** @param resetView true for a new photo (fit to screen); false to keep the zoom and position. */
    fun showBitmap(bitmap: Bitmap, resetView: Boolean) {
        val sizeChanged = bitmap.width != bitmapWidth || bitmap.height != bitmapHeight
        bitmapWidth = bitmap.width
        bitmapHeight = bitmap.height
        setImageBitmap(bitmap)
        if (resetView || sizeChanged) {
            userMoved = false
            fit()
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (!userMoved) fit()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        if (!scaleDetector.isInProgress) gestures.onTouchEvent(event)
        return true
    }

    private fun fit() {
        if (width == 0 || height == 0 || bitmapWidth == 0) return
        fitScale = min(width.toFloat() / bitmapWidth, height.toFloat() / bitmapHeight)
        viewMatrix.setScale(fitScale, fitScale)
        applyMatrix()
    }

    private fun currentScale(): Float {
        viewMatrix.getValues(values)
        return values[Matrix.MSCALE_X]
    }

    private fun zoomBy(factor: Float, focusX: Float, focusY: Float) {
        val current = currentScale()
        val target = (current * factor).coerceIn(fitScale, fitScale * MAX_ZOOM)
        val f = target / current
        viewMatrix.postScale(f, f, focusX, focusY)
        userMoved = true
        applyMatrix()
    }

    /** Keeps the picture on screen: centred when smaller than the view, edge-to-edge when larger. */
    private fun applyMatrix() {
        rect.set(0f, 0f, bitmapWidth.toFloat(), bitmapHeight.toFloat())
        viewMatrix.mapRect(rect)
        val dx = when {
            rect.width() <= width -> (width - rect.width()) / 2f - rect.left
            rect.left > 0f -> -rect.left
            rect.right < width -> width - rect.right
            else -> 0f
        }
        val dy = when {
            rect.height() <= height -> (height - rect.height()) / 2f - rect.top
            rect.top > 0f -> -rect.top
            rect.bottom < height -> height - rect.bottom
            else -> 0f
        }
        viewMatrix.postTranslate(dx, dy)
        imageMatrix = viewMatrix
    }

    private companion object {
        const val MAX_ZOOM = 10f
        const val DOUBLE_TAP_ZOOM = 4f
    }
}
