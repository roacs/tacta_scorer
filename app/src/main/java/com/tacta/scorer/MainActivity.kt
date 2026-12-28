package com.tacta.scorer

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.widget.Button
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var cameraHint: View
    private lateinit var cameraControls: View
    private lateinit var resultPanel: View
    private lateinit var resultImage: ZoomImageView
    private lateinit var sidePanel: View
    private lateinit var scoreText: TextView
    private lateinit var sensitivitySeek: SeekBar
    private lateinit var groupingSeek: SeekBar
    private lateinit var busy: ProgressBar

    private val counter = DotCounter(MAX_DIM)
    private lateinit var cameraExecutor: ExecutorService
    private var imageCapture: ImageCapture? = null
    private var currentPhoto: Bitmap? = null
    private var analysisJob: Job? = null
    private var drawerOpen = false

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, R.string.camera_permission_needed, Toast.LENGTH_LONG).show()
        }

    private val galleryLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) loadFromUri(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (!OpenCVLoader.initLocal()) {
            Toast.makeText(this, R.string.opencv_error, Toast.LENGTH_LONG).show()
            finish()
            return
        }

        setContentView(R.layout.activity_main)
        previewView = findViewById(R.id.previewView)
        cameraHint = findViewById(R.id.cameraHint)
        cameraControls = findViewById(R.id.cameraControls)
        resultPanel = findViewById(R.id.resultPanel)
        resultImage = findViewById(R.id.resultImage)
        sidePanel = findViewById(R.id.sidePanel)
        scoreText = findViewById(R.id.scoreText)
        sensitivitySeek = findViewById(R.id.sensitivitySeek)
        groupingSeek = findViewById(R.id.groupingSeek)
        busy = findViewById(R.id.busy)
        cameraExecutor = Executors.newSingleThreadExecutor()

        findViewById<Button>(R.id.captureButton).setOnClickListener { takePhoto() }
        findViewById<Button>(R.id.galleryButton).setOnClickListener { galleryLauncher.launch("image/*") }
        findViewById<Button>(R.id.retakeButton).setOnClickListener { showCamera() }

        // Re-run the analysis on the same photo when either slider is released.
        val rerun = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {}
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) = runAnalysis()
        }
        sensitivitySeek.setOnSeekBarChangeListener(rerun)
        groupingSeek.setOnSeekBarChangeListener(rerun)
        setUpDrawer()

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (resultPanel.visibility == View.VISIBLE) {
                    if (drawerOpen) setDrawerOpen(false, animate = true) else showCamera()
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::cameraExecutor.isInitialized) cameraExecutor.shutdown()
    }

    // ---- Camera ----------------------------------------------------------------------------

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                    .build()
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, capture)
                imageCapture = capture
            } catch (e: Exception) {
                Toast.makeText(this, R.string.camera_error, Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun takePhoto() {
        val capture = imageCapture
        if (capture == null) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                permissionLauncher.launch(Manifest.permission.CAMERA)
            }
            return
        }
        busy.visibility = View.VISIBLE
        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val photo = try {
                    val rotation = image.imageInfo.rotationDegrees
                    val raw = image.toBitmap().limitedTo(MAX_DIM)
                    if (rotation == 0) raw else Bitmap.createBitmap(
                        raw, 0, 0, raw.width, raw.height,
                        Matrix().apply { postRotate(rotation.toFloat()) }, true,
                    )
                } catch (e: Exception) {
                    null
                } finally {
                    image.close()
                }
                runOnUiThread {
                    if (photo != null) showResultFor(photo) else {
                        busy.visibility = View.GONE
                        Toast.makeText(this@MainActivity, R.string.capture_error, Toast.LENGTH_LONG).show()
                    }
                }
            }

            override fun onError(exception: ImageCaptureException) {
                runOnUiThread {
                    busy.visibility = View.GONE
                    Toast.makeText(this@MainActivity, R.string.capture_error, Toast.LENGTH_LONG).show()
                }
            }
        })
    }

    // ---- Importing from the gallery ---------------------------------------------------------

    private fun loadFromUri(uri: Uri) {
        busy.visibility = View.VISIBLE
        lifecycleScope.launch {
            val bmp = withContext(Dispatchers.IO) { decodeUri(uri) }
            if (bmp != null) showResultFor(bmp) else {
                busy.visibility = View.GONE
                Toast.makeText(this@MainActivity, R.string.load_error, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun decodeUri(uri: Uri): Bitmap? = try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > MAX_DIM * 2) sample *= 2

        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        val decoded = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }

        val orientation = contentResolver.openInputStream(uri)?.use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        } ?: ExifInterface.ORIENTATION_NORMAL

        decoded?.let { applyExif(it, orientation).limitedTo(MAX_DIM) }
    } catch (e: Exception) {
        null
    }

    private fun applyExif(bmp: Bitmap, orientation: Int): Bitmap {
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }

    // ---- Analysis and display ---------------------------------------------------------------

    private fun showResultFor(photo: Bitmap) {
        currentPhoto = photo
        cameraHint.visibility = View.GONE
        cameraControls.visibility = View.GONE
        previewView.visibility = View.GONE
        resultPanel.visibility = View.VISIBLE
        setDrawerOpen(false, animate = false)
        resultImage.showBitmap(photo, resetView = true)
        scoreText.text = ""
        runAnalysis()
    }

    // ---- Slide-out panel ---------------------------------------------------------------------

    /** How far the panel must travel to hide: its content width (the handle stays visible). */
    private fun closedOffset(): Float = PANEL_WIDTH_DP * resources.displayMetrics.density

    private fun setDrawerOpen(open: Boolean, animate: Boolean) {
        drawerOpen = open
        val target = if (open) 0f else closedOffset()
        if (animate) sidePanel.animate().translationX(target).setDuration(180).start()
        else {
            sidePanel.animate().cancel()
            sidePanel.translationX = target
        }
    }

    /** Tap the handle to toggle, or drag it sideways; it settles open or closed when released. */
    private fun setUpDrawer() {
        val handle = findViewById<View>(R.id.drawerHandle)
        val slop = ViewConfiguration.get(this).scaledTouchSlop
        var downX = 0f
        var startOffset = 0f
        var dragging = false

        handle.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    sidePanel.animate().cancel()
                    downX = event.rawX // raw: the handle itself moves while being dragged
                    startOffset = sidePanel.translationX
                    dragging = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = event.rawX - downX
                    if (abs(dx) > slop) dragging = true
                    if (dragging) sidePanel.translationX = (startOffset + dx).coerceIn(0f, closedOffset())
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (dragging) setDrawerOpen(sidePanel.translationX < closedOffset() / 2f, animate = true)
                    else {
                        v.performClick()
                        setDrawerOpen(!drawerOpen, animate = true)
                    }
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    setDrawerOpen(drawerOpen, animate = true)
                    true
                }
                else -> false
            }
        }
    }

    private fun showCamera() {
        analysisJob?.cancel()
        busy.visibility = View.GONE
        resultPanel.visibility = View.GONE
        previewView.visibility = View.VISIBLE
        cameraHint.visibility = View.VISIBLE
        cameraControls.visibility = View.VISIBLE
        currentPhoto = null
    }

    /** Slider 0..100 -> minimum brightness for "white". Right = lower threshold = more sensitive. */
    private fun whiteThreshold(): Int = (235 - sensitivitySeek.progress * 1.2).toInt()

    /** Slider 0..100 -> how different two colours may be and still share a group. Right = looser. */
    private fun groupTolerance(): Double = 8.0 + groupingSeek.progress * 0.3

    private fun runAnalysis() {
        val photo = currentPhoto ?: return
        val threshold = whiteThreshold()
        val tolerance = groupTolerance()
        analysisJob?.cancel()
        busy.visibility = View.VISIBLE
        analysisJob = lifecycleScope.launch {
            val result = try {
                withContext(Dispatchers.Default) { counter.analyze(photo, threshold, tolerance) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                null
            }
            busy.visibility = View.GONE
            if (result != null) render(result)
        }
    }

    private fun render(result: ScoreResult) {
        resultImage.showBitmap(result.annotated, resetView = false) // keep the user's zoom and position

        if (result.groups.isEmpty()) {
            scoreText.text = getString(R.string.no_dots)
            setDrawerOpen(true, animate = true) // the message and sliders are in the panel
            return
        }

        val sb = SpannableStringBuilder()
        for (group in result.groups) {
            val start = sb.length
            sb.append("● ")
            sb.setSpan(ForegroundColorSpan(group.argb), start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.append("${group.name}: ${group.count}\n")
        }
        val totalStart = sb.length
        sb.append("Total: ${result.total}")
        sb.setSpan(StyleSpan(Typeface.BOLD), totalStart, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        scoreText.text = sb
    }

    private companion object {
        const val MAX_DIM = 2000
        const val PANEL_WIDTH_DP = 280f // must match panelContent's width in activity_main.xml
    }
}
