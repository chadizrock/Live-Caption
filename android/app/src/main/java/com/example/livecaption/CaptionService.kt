package com.example.livecaption

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Color
import android.graphics.PixelFormat
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.IntentCompat
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

class CaptionService : Service() {

    companion object {
        const val ACTION_STOP = "com.example.livecaption.STOP"
        private const val CHANNEL_ID = "captions"
        private const val SAMPLE_RATE = 16000
    }

    private val main = Handler(Looper.getMainLooper())
    private val http = OkHttpClient.Builder().pingInterval(20, TimeUnit.SECONDS).build()
    private var projection: MediaProjection? = null
    private var recorder: AudioRecord? = null
    private var socket: WebSocket? = null
    private var worker: Thread? = null
    @Volatile private var running = false
    private var windowManager: WindowManager? = null
    private var overlay: TextView? = null
    private val hideRunnable = Runnable { overlay?.visibility = View.INVISIBLE }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent == null || intent.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (running) return START_NOT_STICKY
        startInForeground()

        val resultCode = intent.getIntExtra("resultCode", 0)
        val data = IntentCompat.getParcelableExtra(intent, "data", Intent::class.java)
        if (data == null) {
            stopSelf()
            return START_NOT_STICKY
        }
        val server = intent.getStringExtra("server") ?: ""
        val src = intent.getStringExtra("src") ?: "auto"
        val tgt = intent.getStringExtra("tgt") ?: "en"

        val mpm = getSystemService(MediaProjectionManager::class.java)
        projection = mpm.getMediaProjection(resultCode, data)
        projection?.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() { stopSelf() }
        }, main)

        running = true
        showOverlay("Connecting to $server ...")
        connect(server, src, tgt)
        startCapture()
        return START_NOT_STICKY
    }

    // ---- foreground notification (required for audio capture)
    private fun startInForeground() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_ID, "Live captions", NotificationManager.IMPORTANCE_LOW))
        val stopIntent = PendingIntent.getService(
            this, 0, Intent(this, CaptionService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE)
        val notification: Notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle("Live captions running")
            .setOngoing(true)
            .addAction(0, "Stop", stopIntent)
            .build()
        ServiceCompat.startForeground(this, 1, notification,
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
    }

    // ---- caption bar drawn over other apps
    private fun showOverlay(initial: String) {
        val tv = TextView(this).apply {
            setTextColor(Color.WHITE)
            setBackgroundColor(0xB3000000.toInt())
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            gravity = Gravity.CENTER
            setPadding(32, 20, 32, 20)
            text = initial
            setOnLongClickListener { stopSelf(); true }
        }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.BOTTOM
            y = 160
        }
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        windowManager?.addView(tv, lp)
        overlay = tv
    }

    // hideAfterMs: finished sentence -> short, still speaking -> safety net, status -> a bit longer
    private fun setCaption(text: String, hideAfterMs: Long = 4000, sentence: Int = 0) {
        main.post {
            val tv = overlay ?: return@post
            tv.setTextColor(if (sentence % 2 == 0) Color.WHITE else 0xFF4DA3FF.toInt())  // white / blue
            tv.text = if (text.length > 160) "..." + text.takeLast(160) else text
            tv.visibility = View.VISIBLE
            main.removeCallbacks(hideRunnable)
            main.postDelayed(hideRunnable, hideAfterMs)
        }
    }

    // ---- WebSocket to the PC
    private fun connect(server: String, src: String, tgt: String) {
        val url = "ws://$server/ws?src=${URLEncoder.encode(src, "UTF-8")}&tgt=${URLEncoder.encode(tgt, "UTF-8")}"
        socket = http.newWebSocket(Request.Builder().url(url).build(), object : WebSocketListener() {
            override fun onMessage(webSocket: WebSocket, text: String) {
                try {
                    val j = JSONObject(text)
                    if (j.getString("type") == "caption") {
                        val done = j.optBoolean("final", false)
                        setCaption(j.optString("translated"), if (done) 1200 else 4000, j.optInt("uid", 0))
                    } else {
                        setCaption(j.optString("text"), 5000)
                    }
                } catch (_: Exception) { }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                setCaption("Connection problem: ${t.message}")
            }
        })
    }

    // ---- capture what other apps are playing and stream it as 16 kHz mono PCM
    private fun startCapture() {
        val proj = projection ?: return
        val config = AudioPlaybackCaptureConfiguration.Builder(proj)
            .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
            .addMatchingUsage(AudioAttributes.USAGE_GAME)
            .addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
            .build()
        val format = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(SAMPLE_RATE)
            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
            .build()
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)

        @Suppress("MissingPermission") // RECORD_AUDIO is requested in MainActivity
        val rec = AudioRecord.Builder()
            .setAudioFormat(format)
            .setBufferSizeInBytes(maxOf(minBuf, SAMPLE_RATE * 2))
            .setAudioPlaybackCaptureConfig(config)
            .build()
        recorder = rec
        rec.startRecording()

        worker = Thread {
            val buf = ByteArray(3200) // 100 ms
            while (running) {
                val n = rec.read(buf, 0, buf.size)
                if (n < 0) break
                if (n > 0) socket?.send(buf.toByteString(0, n))
            }
        }.also { it.start() }
    }

    override fun onDestroy() {
        running = false
        main.removeCallbacksAndMessages(null)
        try { recorder?.stop() } catch (_: Exception) { }
        recorder?.release()
        projection?.stop()
        socket?.close(1000, null)
        http.dispatcher.executorService.shutdown()
        overlay?.let { try { windowManager?.removeView(it) } catch (_: Exception) { } }
        super.onDestroy()
    }
}
